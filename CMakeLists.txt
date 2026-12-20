cmake_minimum_required(VERSION 3.5...3.29)

project(VssExtension)

# The vss extension is written against DuckDB's stable C++ API only
# (tools/cpp/duckdb_cpp.hpp): it includes nothing of the engine. It is built
# twice from the same sources: vss_extension, a static archive linked into the
# DuckDB binaries, and vss_loadable_extension (vss.duckdb_extension), which
# routes every engine call through the extension vtable.

set_extension_version_sources(vss)

set(VSS_INCLUDE_DIRS ${CMAKE_CURRENT_LIST_DIR}/src/include
                     ${DUCKDB_MODULE_BASE_DIR}/tools/cpp)

set(VSS_EXTENSION_FILES src/vss_extension.cpp src/hnsw/hnsw_index.cpp
                        src/hnsw/hnsw_functions.cpp)

build_static_extension_capi_unstable(vss "" ${VSS_EXTENSION_FILES})
target_include_directories(vss_extension PRIVATE ${VSS_INCLUDE_DIRS})
target_link_libraries(vss_extension duckdb_cpp_api)

if(EMSCRIPTEN OR WASM_LOADABLE_EXTENSIONS)
  # The wasm side module is linked from the loadable target's own objects, so it
  # compiles the C++ API itself instead of linking its archive
  build_loadable_extension_capi_unstable(
    vss "" ${VSS_EXTENSION_FILES} ${DUCKDB_MODULE_BASE_DIR}/tools/cpp/duckdb_cpp.cpp)
else()
  build_loadable_extension_capi_unstable(vss "" ${VSS_EXTENSION_FILES})
  target_link_libraries(vss_loadable_extension duckdb_cpp_api_loadable)
endif()
target_compile_definitions(vss_loadable_extension PRIVATE DUCKDB_CPP_API_LOADABLE)
target_include_directories(vss_loadable_extension PRIVATE ${VSS_INCLUDE_DIRS})

install(
  TARGETS vss_extension
  EXPORT "${DUCKDB_EXPORT_SET}"
  LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
  ARCHIVE DESTINATION "${INSTALL_LIB_DIR}")
