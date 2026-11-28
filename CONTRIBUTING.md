# Contributing to libart++

## Building and testing

```sh
cmake -B build && cmake --build build && ctest --test-dir build
```

Before sending a change, also run the suite under the sanitizers:

```sh
cmake -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=undefined" \
      -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build build-san && ctest --test-dir build-san
```

CI runs both on x86-64 Linux (GCC and Clang) and macOS (Apple Clang), and the
plain build with GCC on ARM64 Linux. It does not build `ARTPP_WITH_PSIO`, the
benchmarks or the libFuzzer target: run those yourself if a change touches them.

## What a change needs

- **A bug fix** comes with a test that fails without it. Deterministic guards
  for bugs the fuzzers found live in `tests/regression.cpp`.
- **A new node kind or code path** is reachable from the differential fuzzers
  (`tests/fuzz_map.cpp`, `tests/fuzz_set.cpp`). `tools/coverage.sh` (macOS:
  it needs Homebrew llvm or Xcode's `llvm-cov`) reports header coverage for
  the tests it lists in `TESTS`; that list does not yet include `pool_safety`,
  `regression`, the set tests or `fuzz_set`.
- **A change to `include/artpp/map.hpp` or `include/artpp/pool.hpp`** is run
  through the performance gate before it is sent, and its output goes in the
  pull request. See "The performance gate" below. This is required, not
  advisory: the lookup, scan and lower_bound paths are sensitive to a cache
  line or a register, and a rewrite that visits the same nodes has cost 15-30 %.
- **A performance claim** comes with numbers from the benchmark suite
  (`-DARTPP_BENCHMARKS=ON`), the machine and compiler they were measured on,
  and the comparison run on the same machine, interleaved.
- Public behaviour changes are noted in `CHANGELOG.md` and, where relevant,
  the README.

## The performance gate

```sh
tools/perf_gate.py                    # working tree vs f32e8d9 (June) and vs the merge-base with main
tools/perf_gate.py --baseline <rev>   # working tree vs any commit
```

One command. For each baseline it extracts that commit's `include/`, builds
`bench/bench_main.cpp` twice (against the working tree's headers and against
the baseline's: one harness, so a difference is the library's), runs the two
binaries interleaved (base, tree, tree, base, ...; 5 rounds by default, one
process at a time), and prints, for insert, hit, miss, lbound, scan and erase
on the four workloads (dict, clustered, uniform, sequential) with
`std::allocator` and with `line_pool`, the median of the paired ratios and how
many pairs the working tree won.

- An artpp row **fails** when its median paired ratio is above 1.05 and the
  working tree lost every pair but at most one. Exit status 1.
- libart and `absl::btree_map` are the **control**: their code is the same in
  both binaries. If their median ratio is off by more than 3 % the machine was
  not quiet and the run is inconclusive. Exit status 2; run it again.
- `--pairs`, `--tolerance`, `--control-tolerance`, `--n`, `--contestants` and
  `--bin label=path` (compare binaries you already built) are there when you
  need them; `tools/perf_gate.py --help`.

It needs CMake, a C++20 compiler and Python 3; abseil is fetched if it is not
installed. A full run takes about four minutes per baseline. Run it on a quiet
machine with nothing else of yours running (no builds); it prints the load
average before it starts. CI does not run it.

Two things about measuring this library, both learnt the hard way (issue #20):

- **Compare interleaved, never one run against a remembered number.** There is
  no recorded absolute baseline in the repository for that reason.
- **The harness must not carry a result across a call in a register.** Each
  timed loop in `bench/engine.hpp` calls an out-of-line step that folds its
  result into memory. On AArch64 a callee saves the caller's registers in
  pairs; when a running sum shares a pair with the container pointer or the
  key cursor, the next call's inputs wait for the previous result and
  independent lookups stop overlapping. The same lookup code then measures
  37 ns or 70 ns depending on the register allocation of the loop around it.
  Keep that structure when adding an operation to the benchmark.

## Style

`.clang-format` is not provided; match the surrounding code (three-space
indent). Keep comments about why the code is the way it is.

## Licence

Contributions are accepted under the MIT licence in `LICENSE`.
