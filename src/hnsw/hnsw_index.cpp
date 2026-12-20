#include "hnsw/hnsw_index.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <mutex>
#include <string_view>
#include <thread>

namespace vss {

namespace {

struct MetricEntry {
	const char *name;
	unum::usearch::metric_kind_t kind;
	idx_t strategy;
};

constexpr MetricEntry METRICS[] = {
    {"l2sq", unum::usearch::metric_kind_t::l2sq_k, HNSWIndex::STRATEGY_L2SQ},
    {"cosine", unum::usearch::metric_kind_t::cos_k, HNSWIndex::STRATEGY_COSINE},
    {"ip", unum::usearch::metric_kind_t::ip_k, HNSWIndex::STRATEGY_IP},
};

bool CIEquals(std::string_view a, std::string_view b) {
	return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
		       return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
	       });
}

const MetricEntry *FindMetric(std::string_view name) {
	for (auto &entry : METRICS) {
		if (CIEquals(entry.name, name)) {
			return &entry;
		}
	}
	return nullptr;
}

std::string AllowedMetrics() {
	std::string result;
	for (auto &entry : METRICS) {
		result += result.empty() ? "" : ", ";
		result += "'" + std::string(entry.name) + "'";
	}
	return result;
}

idx_t NextPowerOfTwo(idx_t value) {
	idx_t result = 1;
	while (result < value) {
		result <<= 1;
	}
	return result;
}

int32_t GetIntegerOption(const Value &value, const std::string &name, int32_t minimum) {
	if (value.GetLogicalType().GetTypeId() != LogicalTypeId::INTEGER) {
		throw BinderException("HNSW index '" + name + "' must be an integer");
	}
	auto result = value.Get<int32_t>();
	if (result < minimum) {
		throw BinderException("HNSW index '" + name + "' must be at least " + std::to_string(minimum));
	}
	return result;
}

//! Reads a FLOAT[N] or DOUBLE[N] constant as floats; false when it is NULL or of another size
bool ReadQueryVector(const Value &value, idx_t dimensions, std::vector<float> &out) {
	if (value.IsNull() || value.GetChildCount() != dimensions) {
		return false;
	}
	auto child_type = value.GetLogicalType().GetArrayChildType().GetTypeId();
	out.resize(dimensions);
	for (idx_t i = 0; i < dimensions; i++) {
		auto child = value.GetChild(i);
		if (child.IsNull()) {
			return false;
		}
		if (child_type == LogicalTypeId::FLOAT) {
			out[i] = child.Get<float>();
		} else if (child_type == LogicalTypeId::DOUBLE) {
			out[i] = static_cast<float>(child.Get<double>());
		} else {
			return false;
		}
	}
	return true;
}

//! An ordered scan: searches the index for the best k rows, growing k as DuckDB asks for more. With the row filter of
//! the table scan, it searches only the rows that pass the filters of the query.
class HNSWIndexScan final : public GrowingIndexScan {
public:
	HNSWIndexScan(const IndexScanInit &init, const HNSWIndex &index, std::vector<float> query, idx_t ef_search)
	    : GrowingIndexScan(init), index(index), query(std::move(query)), ef_search(ef_search) {
	}

protected:
	auto Search(idx_t k) -> std::vector<int64_t> override {
		return index.Search(query.data(), k, ef_search, GetRowFilter() ? &*GetRowFilter() : nullptr);
	}

private:
	const HNSWIndex &index;
	std::vector<float> query;
	idx_t ef_search;
};

} // namespace

HNSWIndex::HNSWIndex(IndexType::CreateInput &input) {
	auto reader = input.GetReader();
	if (!reader && input.IsStored()) {
		auto persistence = input.GetContext().GetConfig().TryGetOption("hnsw_enable_experimental_persistence");
		if (!persistence || persistence->value.IsNull() || !persistence->value.Get<bool>()) {
			throw BinderException("HNSW indexes can only be created in in-memory databases, or when the configuration "
			                      "option 'hnsw_enable_experimental_persistence' is set to true.");
		}
	}

	auto metric_kind = unum::usearch::metric_kind_t::l2sq_k;
	unum::usearch::index_dense_config_t config = {};
	// Deletes address entries by row id, which needs the key lookups; a read-only database deletes nothing.
	config.enable_key_lookups = !input.IsReadOnly();
	for (auto name_view : input.GetOptionNames()) {
		std::string name(name_view);
		auto value = *input.GetOption(name);
		if (CIEquals(name, "metric")) {
			if (value.GetLogicalType().GetTypeId() != LogicalTypeId::VARCHAR) {
				throw BinderException("HNSW index 'metric' must be a string");
			}
			auto metric = FindMetric(value.Get<varchar_t>().view());
			if (!metric) {
				throw BinderException("HNSW index 'metric' must be one of: " + AllowedMetrics());
			}
			metric_kind = metric->kind;
		} else if (CIEquals(name, "ef_construction")) {
			config.expansion_add = GetIntegerOption(value, "ef_construction", 1);
		} else if (CIEquals(name, "ef_search")) {
			config.expansion_search = GetIntegerOption(value, "ef_search", 1);
		} else if (CIEquals(name, "M")) {
			config.connectivity = GetIntegerOption(value, "M", 2);
			if (!input.GetOption("M0")) {
				config.connectivity_base = config.connectivity * 2;
			}
		} else if (CIEquals(name, "M0")) {
			config.connectivity_base = GetIntegerOption(value, "M0", 2);
		} else {
			throw BinderException("Unknown option for HNSW index: '" + name + "'");
		}
	}

	if (input.GetKeyCount() != 1) {
		throw BinderException("HNSW indexes can only be created over a single column of keys.");
	}
	auto key_type = input.GetKeyType(0);
	if (key_type.GetTypeId() != LogicalTypeId::ARRAY) {
		throw BinderException("HNSW index keys must be of type FLOAT[N]");
	}
	if (key_type.GetArrayChildType().GetTypeId() != LogicalTypeId::FLOAT) {
		throw BinderException("HNSW index key type must be one of: 'FLOAT[N]'");
	}
	auto dimensions = key_type.GetArraySize();

	unum::usearch::metric_punned_t metric(dimensions, metric_kind, unum::usearch::scalar_kind_t::f32_k);
	index = USearchIndexType::make(metric, config);
	threads = std::max<idx_t>(1, std::thread::hardware_concurrency());

	if (reader) {
		// A stream of this extension starts with a header. One written by the vss extension before it moved to the C
		// API is the bare usearch stream, which starts with the row count of its vectors instead: a header magic as the
		// row count would be over a billion rows.
		char prefix[sizeof(uint32_t)] = {};
		const auto prefix_size = reader->Read(prefix, sizeof(prefix));
		uint32_t magic = 0;
		std::memcpy(&magic, prefix, sizeof(magic));
		idx_t prefix_offset = prefix_size;
		if (prefix_size == sizeof(magic) && magic == IndexWriter::HEADER_MAGIC) {
			if (reader->Read<uint32_t>() != FORMAT_VERSION) {
				throw InvalidInputException("Cannot load HNSW index \"" + std::string(input.GetName()) +
				                            "\": it was stored in an unknown format version");
			}
		} else {
			// the usearch stream re-reads the bytes it starts with
			prefix_offset = 0;
		}
		auto result = index.load_from_stream([&](void *data, std::size_t size) {
			auto out = static_cast<char *>(data);
			while (size > 0 && prefix_offset < prefix_size) {
				*out++ = prefix[prefix_offset++];
				size--;
			}
			return reader->Read(out, size) == static_cast<idx_t>(size);
		});
		if (!result) {
			throw IOException("Cannot load HNSW index \"" + std::string(input.GetName()) +
			                  "\": " + std::string(result.error.what()));
		}
	} else if (auto rows = input.GetBuildTableRowCount()) {
		threads = std::max<idx_t>(threads, *input.GetBuildMaxWorkers());
		index.reserve(unum::usearch::index_limits_t(std::max<idx_t>(*rows, 32), threads));
	} else {
		index.reserve(unum::usearch::index_limits_t(32, threads));
	}
	index_size = index.size();
}

void HNSWIndex::Reserve(idx_t needed) {
	if (needed > index.capacity()) {
		index.reserve(unum::usearch::index_limits_t(NextPowerOfTwo(needed), threads));
	}
}

void HNSWIndex::AddRows(const DataChunk &keys, const Vector &row_ids, std::size_t thread) {
	auto count = keys.GetRowCount();
	if (count == 0) {
		return;
	}
	auto key_vector = keys.GetVector(0);
	key_vector.Flatten();
	auto dimensions = GetVectorSize();
	auto child_view = key_vector.GetChild(0).GetView();
	auto vectors = child_view.Data<float>();
	auto row_id_view = row_ids.GetView();
	auto row_id_data = row_id_view.Data<int64_t>();

	// Grow under the exclusive lock; the adds of the workers of a build share it
	auto needed = index_size.fetch_add(count) + count;
	if (needed > index.capacity()) {
		std::unique_lock<std::shared_mutex> guard(lock);
		Reserve(index_size.load());
	}
	std::shared_lock<std::shared_mutex> guard(lock);
	for (idx_t i = 0; i < count; i++) {
		auto row_id = row_id_data[row_id_view.SelAt(i)];
		auto result = index.add(row_id, vectors + i * dimensions, thread);
		if (!result) {
			throw InternalException("Failed to add to the HNSW index: " + std::string(result.error.what()));
		}
	}
}

auto HNSWIndex::Append(const DataChunk &keys, const Vector &row_ids) -> void {
	AddRows(keys, row_ids, USearchIndexType::any_thread());
}

auto HNSWIndex::Delete(const DataChunk &keys, const Vector &row_ids) -> void {
	auto row_id_view = row_ids.GetView();
	auto row_id_data = row_id_view.Data<int64_t>();
	std::vector<int64_t> to_remove;
	to_remove.reserve(keys.GetRowCount());
	for (idx_t i = 0; i < keys.GetRowCount(); i++) {
		to_remove.push_back(row_id_data[row_id_view.SelAt(i)]);
	}
	if (to_remove.empty()) {
		return;
	}
	auto result = index.remove(to_remove.begin(), to_remove.end());
	if (!result) {
		throw InternalException("Failed to delete from the HNSW index: " + std::string(result.error.what()));
	}
	index_size = index.size();
	if (result.completed != to_remove.size()) {
		throw InternalException("Failed to delete all rows from the HNSW index. Only deleted " +
		                        std::to_string(result.completed) + " out of " + std::to_string(to_remove.size()) +
		                        " indexed rows");
	}
}

auto HNSWIndex::Clear() -> void {
	index.clear();
	index_size = 0;
}

auto HNSWIndex::GetInMemorySize() const -> idx_t {
	return index.memory_usage();
}

auto HNSWIndex::RequestCompaction() const -> void {
	compact_requested = true;
}

auto HNSWIndex::Vacuum() -> void {
	// VACUUM of the table runs this for every index of it: only the index the pragma named compacts
	if (!compact_requested.exchange(false)) {
		return;
	}
	auto result = index.compact();
	if (!result) {
		throw InternalException("Failed to compact the HNSW index: " + std::string(result.error.what()));
	}
	index_size = index.size();
}

auto HNSWIndex::Serialize(IndexWriter &writer) const -> void {
	writer.WriteHeader(FORMAT_VERSION);
	auto result = index.save_to_stream([&](const void *data, std::size_t size) {
		writer.Write(data, size);
		return true;
	});
	if (!result) {
		throw IOException("Failed to write the HNSW index: " + std::string(result.error.what()));
	}
}

auto HNSWIndex::InitLocal(IndexBuildInput &input) -> std::unique_ptr<HNSWBuildLocal> {
	auto local = std::make_unique<HNSWBuildLocal>();
	local->worker_index = input.GetWorkerIndex();
	return local;
}

auto HNSWIndex::Sink(HNSWBuildLocal &local, const DataChunk &keys, const Vector &row_ids, IndexBuildInput &) -> void {
	AddRows(keys, row_ids, local.worker_index);
}

auto HNSWIndex::Combine(HNSWBuildLocal &, IndexBuildInput &) -> void {
}

auto HNSWIndex::GetMetric() const -> std::string {
	for (auto &entry : METRICS) {
		if (entry.kind == index.metric().metric_kind()) {
			return entry.name;
		}
	}
	throw InternalException("Unknown metric kind");
}

auto HNSWIndex::GetStrategy() const -> idx_t {
	for (auto &entry : METRICS) {
		if (entry.kind == index.metric().metric_kind()) {
			return entry.strategy;
		}
	}
	throw InternalException("Unknown metric kind");
}

auto HNSWIndex::GetVectorSize() const -> idx_t {
	return index.dimensions();
}

auto HNSWIndex::GetDefaultEfSearch() const -> idx_t {
	return index.expansion_search();
}

auto HNSWIndex::GetStats() const -> HNSWIndexStats {
	HNSWIndexStats result;
	result.max_level = index.max_level();
	result.count = index.size();
	result.capacity = index.capacity();
	result.approx_size = index.memory_usage();
	for (idx_t i = 0; i < result.max_level; i++) {
		result.level_stats.push_back(index.stats(i));
	}
	return result;
}

auto HNSWIndex::Search(const float *query, idx_t k, idx_t ef_search, const IndexRowFilter *row_filter) const
    -> std::vector<int64_t> {
	if (!row_filter) {
		auto result = index.ef_search(query, k, ef_search);
		std::vector<int64_t> row_ids(result.size());
		result.dump_to(row_ids.data());
		return row_ids;
	}
	auto result =
	    index.filtered_ef_search(query, k, ef_search, [&](int64_t row_id) { return row_filter->Contains(row_id); });
	std::vector<int64_t> row_ids(result.size());
	result.dump_to(row_ids.data());
	// The search accepts only rows of the filter; keep it so should the library ever return others
	row_ids.erase(
	    std::remove_if(row_ids.begin(), row_ids.end(), [&](int64_t row_id) { return !row_filter->Contains(row_id); }),
	    row_ids.end());
	return row_ids;
}

auto HNSWIndex::InitScan(IndexScanInit &init) const -> std::unique_ptr<IndexScan> {
	auto order = init.GetOrder();
	// Every strategy of the index type is offered: decline the distance functions of another metric
	if (!order || order->strategy_id != GetStrategy() || order->arguments.size() != 1) {
		return nullptr;
	}
	std::vector<float> query;
	if (!ReadQueryVector(order->arguments[0], GetVectorSize(), query)) {
		return nullptr;
	}
	auto &config = init.GetContext().GetConfig();
	auto ef_search = GetDefaultEfSearch();
	auto setting = config.TryGetOption("hnsw_ef_search");
	if (setting && !setting->value.IsNull()) {
		auto value = setting->value.Get<int64_t>();
		if (value > 0) {
			ef_search = static_cast<idx_t>(value);
		}
	}
	// Search only the rows that pass the filters of the query, so a selective filter still finds k rows
	auto prefilter = config.TryGetOption("hnsw_prefilter");
	if (!prefilter || prefilter->value.IsNull() || prefilter->value.Get<bool>()) {
		init.RequestRowFilter();
	}
	return std::make_unique<HNSWIndexScan>(init, *this, std::move(query), ef_search);
}

void HNSWIndex::Register(Extension &extension, Factory &factory) {
	auto index_type = IndexType::Create<HNSWIndex>(factory, TYPE_NAME);
	struct DistanceFunction {
		idx_t strategy;
		const char *name;
		//! A similarity: the nearest rows have the largest values
		bool descending;
	};
	static constexpr DistanceFunction FUNCTIONS[] = {
	    {STRATEGY_L2SQ, "array_distance", false},
	    {STRATEGY_L2SQ, "<->", false},
	    {STRATEGY_COSINE, "array_cosine_distance", false},
	    {STRATEGY_COSINE, "<=>", false},
	    {STRATEGY_COSINE, "array_cosine_similarity", true},
	    {STRATEGY_IP, "array_negative_inner_product", false},
	    {STRATEGY_IP, "<#>", false},
	    {STRATEGY_IP, "array_inner_product", true},
	};
	// The functions are symmetric: the key may be either argument. As DuckDB orders by "c - x" or "-x" as by x
	// reversed, the similarities also match ORDER BY 1 - array_cosine_similarity(...) and -array_inner_product(...).
	for (auto &function : FUNCTIONS) {
		for (idx_t key_argument = 0; key_argument < 2; key_argument++) {
			index_type.AddOrderStrategy(function.strategy, function.name)
			    .SetKeyArgument(key_argument)
			    .SetDescending(function.descending)
			    .SetApproximate();
		}
	}
	extension.Register(index_type);
}

} // namespace vss
