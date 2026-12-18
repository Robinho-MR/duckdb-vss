#include "duckdb_cpp_extension.hpp"
#include "hnsw/hnsw_index.hpp"

using namespace duckdb::cxx;

namespace {

// A database opened with the config of an earlier one that loaded the extension already has its options
void RegisterOption(Extension &extension, Context &context, CustomOption &option, const std::string &name) {
	if (context.GetConfig().TryGetOption(name)) {
		return;
	}
	extension.Register(option);
}

void RegisterOptions(Extension &extension, Context &context) {
	auto &factory = context.GetFactory();
	auto persistence = CustomOption::Create(factory);
	persistence.SetName("hnsw_enable_experimental_persistence")
	    .SetType(factory.ParseType("BOOLEAN"))
	    .SetDefaultValue(Value::Create(factory, false))
	    .SetDescription("experimental: enable creating HNSW indexes in persistent databases");
	RegisterOption(extension, context, persistence, "hnsw_enable_experimental_persistence");

	auto ef_search = CustomOption::Create(factory);
	ef_search.SetName("hnsw_ef_search")
	    .SetType(factory.ParseType("BIGINT"))
	    .SetDescription("experimental: override the ef_search parameter when scanning HNSW indexes");
	RegisterOption(extension, context, ef_search, "hnsw_ef_search");

	// Kept so that scripts setting it still run: DuckDB applies the filters of a scan to the rows the index produces
	auto prefilter = CustomOption::Create(factory);
	prefilter.SetName("hnsw_prefilter")
	    .SetType(factory.ParseType("BOOLEAN"))
	    .SetDefaultValue(Value::Create(factory, true))
	    .SetDescription("experimental: apply static table filters before searching HNSW indexes");
	RegisterOption(extension, context, prefilter, "hnsw_prefilter");
}

} // namespace

DUCKDB_CPP_EXTENSION_ENTRYPOINT(Extension &extension, Context &context) {
	auto &factory = context.GetFactory();
	RegisterOptions(extension, context);
	vss::HNSWIndex::Register(extension, factory);
	vss::RegisterHNSWFunctions(extension, factory);
}
