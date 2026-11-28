# libart++ — artpp::map, a header-only adaptive-radix-tree map for C++20.
#
# Standalone-buildable: clone + `cmake -B build && cmake --build build` needs a
# C++20 compiler and nothing else. Options:
#   ARTPP_TESTS       (default ON when top-level)  functional suite, `ctest` runs it
#   ARTPP_BENCHMARKS  (default OFF)  benchmark/compare suite — vendors upstream
#                     libart (external/libart, BSD-3) and uses absl::btree via
#                     find_package, falling back to FetchContent of abseil-cpp
#   ARTPP_WITH_PSIO   (default OFF)  psio `key`-format codec adapter + its test;
#                     psio is located via ARTPP_PSIO_SOURCE_DIR, find_package,
#                     or FetchContent from github.com/gofractally/psio
cmake_minimum_required(VERSION 3.20)

# project() only when top-level (the psio dependency pattern): embedded via
# FetchContent, the parent's project() has already set up the toolchain.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
   project(artpp VERSION 0.1.0 LANGUAGES C CXX)  # C: vendored libart (benchmarks)
   set(ARTPP_TOPLEVEL ON)
else()
   set(ARTPP_TOPLEVEL OFF)
endif()

option(ARTPP_TESTS      "Build artpp tests"                          ${ARTPP_TOPLEVEL})
option(ARTPP_BENCHMARKS "Build benchmark/compare suite (libart, absl::btree)" OFF)
option(ARTPP_WITH_PSIO  "Enable the psio key-format codec adapter"   OFF)
option(ARTPP_FUZZER     "Build the coverage-guided libFuzzer target (-fsanitize=fuzzer)" OFF)
option(ARTPP_BENCH_FILEBACKED "Build artpp_bench_filebacked alone (needs the Boost headers)" OFF)
set(ARTPP_PSIO_SOURCE_DIR "" CACHE PATH "Existing psio checkout (repo root) to use instead of fetching")

# ── the library: header-only ─────────────────────────────────────────────────
add_library(artpp INTERFACE)
add_library(artpp::artpp ALIAS artpp)
target_include_directories(artpp INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_compile_features(artpp INTERFACE cxx_std_20)

# Install rules only when top-level: embedded via FetchContent/add_subdirectory the
# parent decides what it installs. After `cmake --install`, consumers use
#   find_package(artpp 0.1 REQUIRED)  +  target_link_libraries(... artpp::artpp)
if(ARTPP_TOPLEVEL)
   include(GNUInstallDirs)
   include(CMakePackageConfigHelpers)
   set(ARTPP_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/artpp)
   install(DIRECTORY include/artpp TYPE INCLUDE)
   install(TARGETS artpp EXPORT artppTargets)
   install(EXPORT artppTargets NAMESPACE artpp:: DESTINATION ${ARTPP_CMAKE_DIR})
   configure_package_config_file(cmake/artppConfig.cmake.in
       ${CMAKE_CURRENT_BINARY_DIR}/artppConfig.cmake INSTALL_DESTINATION ${ARTPP_CMAKE_DIR})
   # header-only: the package is the same for every architecture
   write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/artppConfigVersion.cmake
       VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT)
   install(FILES ${CMAKE_CURRENT_BINARY_DIR}/artppConfig.cmake
                 ${CMAKE_CURRENT_BINARY_DIR}/artppConfigVersion.cmake
           DESTINATION ${ARTPP_CMAKE_DIR})
   install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/artpp)
endif()

# ── optional: psio key-format adapter ────────────────────────────────────────
if(ARTPP_WITH_PSIO)
   include(FetchContent)
   if(ARTPP_PSIO_SOURCE_DIR)
      FetchContent_Declare(psio SOURCE_DIR ${ARTPP_PSIO_SOURCE_DIR}/cpp)
   else()
      find_package(psio QUIET)
      if(NOT psio_FOUND)
         FetchContent_Declare(psio
             GIT_REPOSITORY https://github.com/gofractally/psio.git
             GIT_TAG        main
             SOURCE_SUBDIR  cpp)
      endif()
   endif()
   if(NOT psio_FOUND)
      FetchContent_MakeAvailable(psio)
   endif()
endif()

# ── tests ────────────────────────────────────────────────────────────────────
if(ARTPP_TESTS)
   enable_testing()

   function(artpp_test name)               # artpp_test(<name> [EXTRA_OPTS...])
      add_executable(artpp_${name} tests/${name}.cpp)
      target_link_libraries(artpp_${name} PRIVATE artpp)
      target_compile_options(artpp_${name} PRIVATE -Wall -Werror=switch ${ARGN})
      set_target_properties(artpp_${name} PROPERTIES
          RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
      add_test(NAME ${name} COMMAND artpp_${name})
   endfunction()

   artpp_test(smoke            -O2 -g)
   artpp_test(set_smoke        -O2 -g)  # artpp::set facade over map<Key, none_t>
   artpp_test(set_conformance  -O2 -g)  # STL contracts for artpp::set + line_pool attach
   artpp_test(conformance      -O2 -g)
   artpp_test(reverse_iter     -O2 -g)
   # fault injection: -O1 keeps every allocation point distinct for the sweep
   artpp_test(exception_safety -O1 -g)
   artpp_test(wide_stems       -O3 -DNDEBUG)
   artpp_test(persistence      -O2 -g)  # file-backed line_pool survives close + reopen
   artpp_test(pool_safety      -O2 -g)  # file-backed line_pool: lifecycle and validation on reopen
   artpp_test(fuzz_map         -O2 -g)  # differential fuzzer vs std::map (standalone RNG runner)
   artpp_test(fuzz_set         -O2 -g)  # differential fuzzer vs std::set (suffix-in-handle path)
   artpp_test(regression       -O2 -g)  # deterministic guards for fuzzer-caught (planted) bugs
   if(ARTPP_WITH_PSIO)
      artpp_test(psio_codec -O2 -g)
      target_link_libraries(artpp_psio_codec PRIVATE psio)
   endif()
endif()

# ── coverage-guided fuzzer (opt-in; needs a clang with the fuzzer runtime) ─────
# Same source as the artpp_fuzz_map ctest binary, but built as a libFuzzer target with
# ASan+UBSan: `cmake -DARTPP_FUZZER=ON …` then `bin/artpp_fuzzer -max_total_time=60`.
if(ARTPP_FUZZER)
   # libFuzzer needs the compiler's fuzzer runtime — Apple Command Line Tools clang ships none.
   # Probe by trying to link a fuzzer stub; skip with a clear note rather than a cryptic link error.
   include(CheckCXXSourceCompiles)
   set(CMAKE_REQUIRED_FLAGS "-fsanitize=fuzzer")
   check_cxx_source_compiles(
       "extern \"C\" int LLVMFuzzerTestOneInput(const unsigned char*, unsigned long) { return 0; }"
       ARTPP_HAVE_FUZZER_RT)
   unset(CMAKE_REQUIRED_FLAGS)
   if(ARTPP_HAVE_FUZZER_RT)
      add_executable(artpp_fuzzer tests/fuzz_map.cpp)
      target_link_libraries(artpp_fuzzer PRIVATE artpp)
      target_compile_definitions(artpp_fuzzer PRIVATE ARTPP_LIBFUZZER)
      target_compile_options(artpp_fuzzer PRIVATE -O1 -g -fsanitize=fuzzer,address,undefined)
      target_link_options(artpp_fuzzer PRIVATE -fsanitize=fuzzer,address,undefined)
      set_target_properties(artpp_fuzzer PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
   else()
      message(STATUS "ARTPP_FUZZER=ON but this toolchain lacks the libFuzzer runtime; skipping "
                     "artpp_fuzzer. Use a libFuzzer-capable clang (e.g. Homebrew llvm). The "
                     "standalone artpp_fuzz_map test covers the default toolchain.")
   endif()
endif()

# ── benchmark / compare suite ────────────────────────────────────────────────
# A single templated engine instantiated per contestant — identical code drives
# artpp, upstream libart, absl::btree_map and std::map, so the comparison has no
# per-library bench deviations. Results print as a table and land in results.csv.
if(ARTPP_BENCHMARKS)
   # upstream libart, vendored (external/libart, see PROVENANCE.md) — bench-only
   add_library(artpp_vendor_libart STATIC external/libart/art.c)
   target_include_directories(artpp_vendor_libart PUBLIC external/libart)
   target_compile_options(artpp_vendor_libart PRIVATE -O3 -DNDEBUG -w)

   # absl::btree — prefer an installed abseil, else fetch it
   find_package(absl QUIET)
   if(NOT absl_FOUND)
      include(FetchContent)
      set(ABSL_PROPAGATE_CXX_STD ON)
      set(ABSL_ENABLE_INSTALL OFF)
      FetchContent_Declare(abseil
          GIT_REPOSITORY https://github.com/abseil/abseil-cpp.git
          GIT_TAG        20240722.0)
      FetchContent_MakeAvailable(abseil)
   endif()

   add_executable(artpp_bench bench/bench_main.cpp)
   target_link_libraries(artpp_bench PRIVATE artpp artpp_vendor_libart absl::btree)
   target_compile_options(artpp_bench PRIVATE -O3 -DNDEBUG -Wall -Werror=switch)
   set_target_properties(artpp_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

   # The same harness compiled against ANOTHER copy of the headers (a baseline commit's
   # include/ directory): tools/perf_gate.py builds this to compare two library versions
   # with one benchmark, so a difference between the two binaries is the library's.
   set(ARTPP_BENCH_BASELINE_INCLUDE "" CACHE PATH
       "include/ directory of a baseline artpp; builds artpp_bench_base against it")
   if(ARTPP_BENCH_BASELINE_INCLUDE)
      add_executable(artpp_bench_base bench/bench_main.cpp)
      target_include_directories(artpp_bench_base BEFORE PRIVATE ${ARTPP_BENCH_BASELINE_INCLUDE})
      target_link_libraries(artpp_bench_base PRIVATE artpp artpp_vendor_libart absl::btree)
      target_compile_options(artpp_bench_base PRIVATE -O3 -DNDEBUG -Wall -Werror=switch)
      set_target_properties(artpp_bench_base PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
   endif()

   # double-keyed comparison (needs psio's order-preserving key codec): demonstrates
   # artpp::map<double> vs std::map<double> vs absl::btree_map<double>. Only when psio is on.
   if(ARTPP_WITH_PSIO)
      add_executable(artpp_bench_double bench/bench_double.cpp)
      target_link_libraries(artpp_bench_double PRIVATE artpp psio absl::btree artpp_vendor_libart)
      target_compile_options(artpp_bench_double PRIVATE -O3 -DNDEBUG -Wall -Werror=switch)
      set_target_properties(artpp_bench_double PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
   endif()

   # 32-byte buffer keys (hashes/UUIDs/composite) — art_map can't represent these
   add_executable(artpp_bench_buffer bench/bench_buffer.cpp)
   target_link_libraries(artpp_bench_buffer PRIVATE artpp absl::btree artpp_vendor_libart)
   target_compile_options(artpp_bench_buffer PRIVATE -O3 -DNDEBUG -Wall -Werror=switch)
   set_target_properties(artpp_bench_buffer PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

   # same keys as std::array<u8,32> VALUE-type (inline, no per-key std::string heap alloc):
   # isolates the data-structure cost from std::string's allocation for the comparison maps
   add_executable(artpp_bench_buffer_array bench/bench_buffer_array.cpp)
   target_link_libraries(artpp_bench_buffer_array PRIVATE artpp absl::btree artpp_vendor_libart)
   target_compile_options(artpp_bench_buffer_array PRIVATE -O3 -DNDEBUG -Wall -Werror=switch)
   set_target_properties(artpp_bench_buffer_array PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

   # occupancy + perf-per-byte diagnostic — the data behind compact_map's capacity-hint crossover
   # (flat vs the cnode density ladder: node-kind census, full-occupancy histogram, bytes/key over
   # the line_pool, and a perf-per-byte composite). artpp-only; run alone for clean numbers.
   add_executable(artpp_widen_probe bench/widen_probe.cpp)
   target_link_libraries(artpp_widen_probe PRIVATE artpp)
   target_compile_options(artpp_widen_probe PRIVATE -O3 -DNDEBUG -Wall -Werror=switch)
   set_target_properties(artpp_widen_probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

   # memory footprint probe: bytes/key per contestant per distribution (run alone). It reads
   # the allocator's own in-use total: the malloc zone statistics on Apple platforms,
   # mallinfo2() on glibc (2.33 or later). Any other C library: the target is left out.
   include(CheckCXXSymbolExists)
   check_cxx_symbol_exists(mallinfo2 "malloc.h" ARTPP_HAVE_MALLINFO2)
   if(APPLE OR ARTPP_HAVE_MALLINFO2)
      add_executable(artpp_mem_probe bench/mem_probe.cpp)
      target_link_libraries(artpp_mem_probe PRIVATE artpp artpp_vendor_libart absl::btree)
      target_compile_options(artpp_mem_probe PRIVATE -O3 -DNDEBUG -Wall -Werror=switch)
      set_target_properties(artpp_mem_probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
   else()
      message(STATUS "artpp_mem_probe: not built (needs Apple malloc zones or glibc mallinfo2)")
   endif()

   # artpp::set<string_view> vs std::set<string>: find ns/op + bytes/key (counting allocator),
   # three workloads at 2M keys (random 16B, alnum 16B, short 3-7B). artpp-only deps; run alone.
   add_executable(artpp_set_bench bench/set_bench.cpp)
   target_link_libraries(artpp_set_bench PRIVATE artpp)
   target_compile_options(artpp_set_bench PRIVATE -O3 -DNDEBUG -Wall -Werror=switch)
   set_target_properties(artpp_set_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

   # artpp::set vs absl::btree_set vs std::set (ordered): find/insert ns + bytes/key, three
   # workloads, counting allocator. The headline ordered comparison.
   add_executable(artpp_ordered_bench bench/ordered_bench.cpp)
   target_link_libraries(artpp_ordered_bench PRIVATE artpp absl::btree)
   target_compile_options(artpp_ordered_bench PRIVATE -O3 -DNDEBUG -Wall -Werror=switch)
   set_target_properties(artpp_ordered_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()

# ── file-backed comparison ───────────────────────────────────────────────────
# artpp::map on a file-backed line_pool against boost::multi_index_container in a
# Boost.Interprocess managed mapped file (bench/bench_filebacked.cpp). Part of
# ARTPP_BENCHMARKS, or on its own with ARTPP_BENCH_FILEBACKED (no libart, no abseil).
# Needs only the Boost headers (Interprocess and MultiIndex are header-only); without
# them the target is left out.
if(ARTPP_BENCHMARKS OR ARTPP_BENCH_FILEBACKED)
   find_path(ARTPP_BOOST_INCLUDE_DIR
             NAMES boost/interprocess/managed_mapped_file.hpp
             HINTS ${BOOST_ROOT} ${Boost_INCLUDE_DIR} /opt/homebrew/include /usr/local/include)
   if(ARTPP_BOOST_INCLUDE_DIR AND EXISTS "${ARTPP_BOOST_INCLUDE_DIR}/boost/multi_index_container.hpp")
      add_executable(artpp_bench_filebacked bench/bench_filebacked.cpp)
      target_link_libraries(artpp_bench_filebacked PRIVATE artpp)
      target_include_directories(artpp_bench_filebacked SYSTEM PRIVATE ${ARTPP_BOOST_INCLUDE_DIR})
      target_compile_options(artpp_bench_filebacked PRIVATE -O3 -DNDEBUG -Wall -Werror=switch)
      set_target_properties(artpp_bench_filebacked PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
   else()
      message(STATUS "artpp_bench_filebacked: Boost headers (Interprocess, MultiIndex) not found - skipped")
   endif()
endif()
