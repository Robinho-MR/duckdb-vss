#include "duckdb_cpp_extension.hpp"
#include "hnsw/hnsw_index.hpp"

using namespace duckdb::cxx;

namespace {

void RegisterOptions(Extension &extension, Context &context) {
	auto &factory = context.GetFactory();
	auto persistence = CustomOption::Create(factory);
	persistence.SetName("hnsw_enable_experimental_persistence")
	    .SetType(factory.ParseType("BOOLEAN"))
	    .SetDefaultValue(Value::Create(factory, false))
	    .SetDescription("experimental: enable creating HNSW indexes in persistent databases");
	extension.Register(persistence);

	auto ef_search = CustomOption::Create(factory);
	ef_search.SetName("hnsw_ef_search")
	    .SetType(factory.ParseType("BIGINT"))
	    .SetDescription("experimental: override the ef_search parameter when scanning HNSW indexes");
	extension.Register(ef_search);

	auto prefilter = CustomOption::Create(factory);
	prefilter.SetName("hnsw_prefilter")
	    .SetType(factory.ParseType("BOOLEAN"))
	    .SetDefaultValue(Value::Create(factory, true))
	    .SetDescription("experimental: apply static table filters before searching HNSW indexes");
	extension.Register(prefilter);
}

} // namespace

DUCKDB_CPP_EXTENSION_ENTRYPOINT(Extension &extension, Context &context) {
	auto &factory = context.GetFactory();
	RegisterOptions(extension, context);
	vss::HNSWIndex::Register(extension, factory);
	vss::RegisterHNSWFunctions(extension, factory);
}
