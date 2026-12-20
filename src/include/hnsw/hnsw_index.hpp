#pragma once

#include "duckdb_cpp.hpp"
#include "usearch/duckdb_usearch.hpp"

#include <atomic>
#include <cstdint>
#include <shared_mutex>
#include <string>
#include <vector>

namespace vss {

using namespace duckdb::cxx;

//! The local state of a worker of a parallel build: only its worker index
struct HNSWBuildLocal {
	idx_t worker_index = 0;
};

//! The statistics of an HNSW index, for hnsw_index_info()
struct HNSWIndexStats {
	idx_t max_level = 0;
	idx_t count = 0;
	idx_t capacity = 0;
	idx_t approx_size = 0;
	std::vector<unum::usearch::index_dense_gt<int64_t>::stats_t> level_stats;
};

//! An HNSW index over one FLOAT[N] key, backed by a usearch dense index
class HNSWIndex final : public IndexBuilder<HNSWBuildLocal> {
public:
	static constexpr const char *TYPE_NAME = "HNSW";
	//! The format version of the stream the index is stored as
	static constexpr uint32_t FORMAT_VERSION = 1;

	//! The strategy ids of the distance functions, one per metric
	static constexpr idx_t STRATEGY_L2SQ = 1;
	static constexpr idx_t STRATEGY_COSINE = 2;
	static constexpr idx_t STRATEGY_IP = 3;

	using USearchIndexType = unum::usearch::index_dense_gt<int64_t>;

	explicit HNSWIndex(IndexType::CreateInput &input);

	//! Registers the index type and its order strategies
	static void Register(Extension &extension, Factory &factory);

public:
	auto Append(const DataChunk &keys, const Vector &row_ids) -> void override;
	auto Delete(const DataChunk &keys, const Vector &row_ids) -> void override;
	auto Clear() -> void override;
	auto GetInMemorySize() const -> idx_t override;
	auto Vacuum() -> void override;
	auto InitScan(IndexScanInit &init) const -> std::unique_ptr<IndexScan> override;
	auto Serialize(IndexWriter &writer) const -> void override;

	auto InitLocal(IndexBuildInput &input) -> std::unique_ptr<HNSWBuildLocal> override;
	auto Sink(HNSWBuildLocal &local, const DataChunk &keys, const Vector &row_ids, IndexBuildInput &input)
	    -> void override;
	auto Combine(HNSWBuildLocal &local, IndexBuildInput &input) -> void override;

	//! The name of the metric: l2sq, cosine or ip
	auto GetMetric() const -> std::string;
	auto GetVectorSize() const -> idx_t;
	auto GetStats() const -> HNSWIndexStats;
	//! The strategy id of the metric of the index
	auto GetStrategy() const -> idx_t;
	//! Searches for the `k` nearest rows of `query`, among the rows of the row filter if there is one
	auto Search(const float *query, idx_t k, idx_t ef_search, const IndexRowFilter *row_filter) const
	    -> std::vector<int64_t>;
	auto GetDefaultEfSearch() const -> idx_t;
	//! Has the next vacuum of the index compact it, for PRAGMA hnsw_compact_index. Safe next to scans.
	auto RequestCompaction() const -> void;

private:
	//! Adds the rows of `keys`, on the usearch thread slot `thread`
	void AddRows(const DataChunk &keys, const Vector &row_ids, std::size_t thread);
	//! Grows the index to hold `needed` vectors
	void Reserve(idx_t needed);

private:
	mutable USearchIndexType index;
	//! Guards the growth of the index during a parallel build
	std::shared_mutex lock;
	std::atomic<idx_t> index_size {0};
	//! The usearch thread slots, at least the workers of a parallel build
	idx_t threads = 1;
	//! Whether the next vacuum compacts the index: only PRAGMA hnsw_compact_index compacts, VACUUM alone does not
	mutable std::atomic<bool> compact_requested {false};
};

//! Registers pragma_hnsw_index_info(), PRAGMA hnsw_compact_index and the vss_join/vss_match macros
void RegisterHNSWFunctions(Extension &extension, Factory &factory);

} // namespace vss
