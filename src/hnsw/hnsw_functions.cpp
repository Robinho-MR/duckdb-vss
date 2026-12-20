#include "hnsw/hnsw_index.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace vss {

namespace {

//----------------------------------------------------------------------------------------------------------------------
// pragma_hnsw_index_info()
//----------------------------------------------------------------------------------------------------------------------

struct IndexInfoRow {
	std::string catalog_name;
	std::string schema_name;
	std::string index_name;
	std::string table_name;
	std::string metric;
	idx_t dimensions;
	HNSWIndexStats stats;
};

struct IndexInfoData {
	std::vector<IndexInfoRow> rows;
	bool operator==(const IndexInfoData &) const {
		return false;
	}
};

struct IndexInfoPosition {
	idx_t position = 0;
};

constexpr const char *LEVEL_STATS_TYPE = "STRUCT(nodes BIGINT, edges BIGINT, max_edges BIGINT, allocated_bytes BIGINT)";

void IndexInfoBind(TableFunction::BindInput &input) {
	auto &factory = input.GetContext().GetFactory();
	auto varchar = factory.ParseType("VARCHAR");
	auto bigint = factory.ParseType("BIGINT");
	input.AddResultColumn("catalog_name", varchar);
	input.AddResultColumn("schema_name", varchar);
	input.AddResultColumn("index_name", varchar);
	input.AddResultColumn("table_name", varchar);
	input.AddResultColumn("metric", varchar);
	input.AddResultColumn("dimensions", bigint);
	input.AddResultColumn("count", bigint);
	input.AddResultColumn("capacity", bigint);
	input.AddResultColumn("approx_memory_usage", bigint);
	input.AddResultColumn("levels", bigint);
	input.AddResultColumn("levels_stats", factory.ParseType(std::string(LEVEL_STATS_TYPE) + "[]"));

	IndexInfoData data;
	input.GetContext().VisitIndexes(HNSWIndex::TYPE_NAME, [&](VisitedIndex &visited) {
		auto &index = visited.GetIndex<HNSWIndex>();
		data.rows.push_back({std::string(visited.GetCatalogName()), std::string(visited.GetSchemaName()),
		                     std::string(visited.GetIndexName()), std::string(visited.GetTableName()),
		                     index.GetMetric(), index.GetVectorSize(), index.GetStats()});
	});
	input.SetBindData<IndexInfoData>(std::move(data));
}

void IndexInfoInit(TableFunction::InitGlobalInput &input) {
	input.SetGlobalState<IndexInfoPosition>();
}

auto MakeBigint(Factory &factory, idx_t value) -> Value {
	return Value::Create(factory, static_cast<int64_t>(value));
}

void IndexInfoExec(TableFunction::ExecInput &input) {
	auto &data = input.GetBindData<IndexInfoData>();
	auto &position = input.GetGlobalState<IndexInfoPosition>();
	auto &factory = input.GetContext().GetFactory();
	auto chunk = input.GetOutputChunk();
	// A few rows at a time: within the smallest vector size the engine can be built with
	auto count = std::min<idx_t>(2, data.rows.size() - position.position);
	for (idx_t col = 0; col < 11; col++) {
		chunk.GetVector(col).SetSize(count);
	}
	for (idx_t i = 0; i < count; i++) {
		auto &row = data.rows[position.position++];
		idx_t col = 0;
		chunk.GetVector(col++).SetValue(i, Value::Create(factory, varchar_t(row.catalog_name)));
		chunk.GetVector(col++).SetValue(i, Value::Create(factory, varchar_t(row.schema_name)));
		chunk.GetVector(col++).SetValue(i, Value::Create(factory, varchar_t(row.index_name)));
		chunk.GetVector(col++).SetValue(i, Value::Create(factory, varchar_t(row.table_name)));
		chunk.GetVector(col++).SetValue(i, Value::Create(factory, varchar_t(row.metric)));
		chunk.GetVector(col++).SetValue(i, MakeBigint(factory, row.dimensions));
		chunk.GetVector(col++).SetValue(i, MakeBigint(factory, row.stats.count));
		chunk.GetVector(col++).SetValue(i, MakeBigint(factory, row.stats.capacity));
		chunk.GetVector(col++).SetValue(i, MakeBigint(factory, row.stats.approx_size));
		chunk.GetVector(col++).SetValue(i, MakeBigint(factory, row.stats.max_level));
		std::vector<Value> levels;
		for (auto &stat : row.stats.level_stats) {
			std::vector<std::pair<std::string, Value>> fields;
			fields.emplace_back("nodes", MakeBigint(factory, stat.nodes));
			fields.emplace_back("edges", MakeBigint(factory, stat.edges));
			fields.emplace_back("max_edges", MakeBigint(factory, stat.max_edges));
			fields.emplace_back("allocated_bytes", MakeBigint(factory, stat.allocated_bytes));
			levels.push_back(Value::CreateStruct(factory, fields));
		}
		auto level_value = levels.empty() ? Value::CreateList(factory, factory.ParseType(LEVEL_STATS_TYPE))
		                                  : Value::CreateList(factory, levels);
		chunk.GetVector(col++).SetValue(i, level_value);
	}
}

//----------------------------------------------------------------------------------------------------------------------
// PRAGMA hnsw_compact_index
//----------------------------------------------------------------------------------------------------------------------

std::string QuoteIdentifier(std::string_view name) {
	std::string result = "\"";
	for (auto c : name) {
		result += c;
		if (c == '"') {
			result += '"';
		}
	}
	return result + "\"";
}

//! Splits `[catalog.][schema.]name` at its dots
std::vector<std::string> SplitQualifiedName(const std::string &name) {
	std::vector<std::string> parts;
	std::string current;
	for (auto c : name) {
		if (c == '.') {
			parts.push_back(current);
			current.clear();
		} else {
			current += c;
		}
	}
	parts.push_back(current);
	return parts;
}

// Marks the index for compaction, then runs VACUUM on its table: the vacuum compacts only the marked index
std::string CompactIndexQuery(PragmaFunction::QueryInput &input) {
	auto argument = input.GetConstantArgument(0);
	if (argument.IsNull() || argument.GetLogicalType().GetTypeId() != LogicalTypeId::VARCHAR) {
		throw BinderException("Expected a string argument for hnsw_compact_index");
	}
	auto index_name = std::string(argument.Get<varchar_t>().view());
	auto parts = SplitQualifiedName(index_name);
	if (parts.size() > 3) {
		throw BinderException("Index " + index_name + " not found");
	}
	IndexVisitFilter filter;
	filter.index_name = parts.back();
	if (parts.size() >= 2) {
		filter.schema = parts[parts.size() - 2];
	}
	if (parts.size() == 3) {
		filter.catalog = parts[0];
	}
	std::string query;
	input.GetContext().VisitIndexes(
	    HNSWIndex::TYPE_NAME,
	    [&](VisitedIndex &visited) {
		    visited.GetIndex<HNSWIndex>().RequestCompaction();
		    query = "VACUUM " + QuoteIdentifier(visited.GetCatalogName()) + "." +
		            QuoteIdentifier(visited.GetSchemaName()) + "." + QuoteIdentifier(visited.GetTableName());
		    visited.Stop();
	    },
	    filter);
	if (query.empty()) {
		throw BinderException("Index " + index_name + " not found");
	}
	return query;
}

//----------------------------------------------------------------------------------------------------------------------
// vss_join / vss_match
//----------------------------------------------------------------------------------------------------------------------

constexpr const char *VSS_JOIN_MACRO = R"(
SELECT
	score,
	left_tbl,
	right_tbl,
FROM
	(SELECT * FROM query_table(left_table::VARCHAR)) as left_tbl,
	(
		SELECT
			struct_pack(*columns([x for x in (matches.*) if x != 'score'])) as right_tbl,
			matches.score as score
		FROM (
			SELECT (
				unnest(
					CASE WHEN metric = 'l2sq' OR metric = 'l2'
						THEN min_by(tbl, tbl.score, k)
						ELSE max_by(tbl, tbl.score, k)
					END,
					max_depth := 2
				)
			) as result
			FROM (
				SELECT
				*,
				CASE
					WHEN metric = 'l2sq' OR metric = 'l2'
					THEN array_distance(left_col, right_col)
					WHEN metric = 'cosine' OR metric = 'cos'
					THEN array_cosine_similarity(left_col, right_col)
					WHEN metric = 'ip'
					THEN array_inner_product(left_col, right_col)
					ELSE error('Unknown metric')
				END as score,
				FROM query_table(right_table::VARCHAR)
			) as tbl
		) as matches
	)
)";

constexpr const char *VSS_MATCH_MACRO = R"(
SELECT
	right_tbl as matches,
FROM
	(
		SELECT (
			CASE WHEN metric = 'l2sq' OR metric = 'l2'
				THEN min_by({'score': score, 'row': t}, score, k)
				ELSE max_by({'score': score, 'row': t}, score, k)
			END
		) as right_tbl
		FROM (
			SELECT
			CASE
				WHEN metric = 'l2sq' OR metric = 'l2'
				THEN array_distance(left_col, right_col)
				WHEN metric = 'cosine' OR metric = 'cos'
				THEN array_cosine_similarity(left_col, right_col)
				WHEN metric = 'ip'
				THEN array_inner_product(left_col, right_col)
				ELSE error('Unknown metric')
			END as score,
			tbl as t,
			FROM (SELECT * FROM query_table(right_table::VARCHAR)) as tbl
		)
	)
)";

void RegisterTableMacro(Extension &extension, Factory &factory, const std::string &name, const char *body,
                        const std::vector<std::string> &parameters) {
	auto macro = MacroFunction::CreateTable(factory);
	macro.SetName(name).SetBody(body);
	auto any = factory.CreateType(LogicalTypeId::ANY);
	auto signature = macro.GetSignature();
	for (auto &parameter : parameters) {
		signature.AddParameter(parameter, any);
	}
	signature.AddParameter("metric", any, Value::Create(factory, varchar_t("l2sq")));
	extension.Register(macro);
}

} // namespace

void RegisterHNSWFunctions(Extension &extension, Factory &factory) {
	auto info = TableFunction::Create(factory);
	info.SetName("pragma_hnsw_index_info");
	info.SetBindCallback(IndexInfoBind).SetInitGlobalCallback(IndexInfoInit).SetExecCallback(IndexInfoExec);
	extension.Register(info);

	auto compact = PragmaFunction::Create(factory);
	compact.SetName("hnsw_compact_index")
	    .SetQueryCallback(CompactIndexQuery)
	    .WithSignature([&](FunctionSignature &sig) { sig.AddParameter("index_name", factory.ParseType("VARCHAR")); });
	extension.Register(compact);

	RegisterTableMacro(extension, factory, "vss_join", VSS_JOIN_MACRO,
	                   {"left_table", "right_table", "left_col", "right_col", "k"});
	RegisterTableMacro(extension, factory, "vss_match", VSS_MATCH_MACRO, {"right_table", "left_col", "right_col", "k"});
}

} // namespace vss
