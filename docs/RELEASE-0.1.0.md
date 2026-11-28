# libart++ 0.1.0

libart++ is a header-only C++20 library: `artpp::map<Key, T>` and
`artpp::set<Key>`, ordered associative containers built on an adaptive radix
tree. They have the `std::map` / `std::set` interface (ordered iteration in
both directions, `lower_bound` / `upper_bound`, `find` / `erase` / `at` /
`operator[]`, allocator awareness), and every operation costs O(key length),
independent of the number of elements. Keys are typed through `key_codec`
(strings, byte vectors and integers built in; integers iterate in numeric
order). The bundled `line_pool` allocator gives 4-byte node handles and
file-backed stores that reopen without a rebuild. This is the first release.

## What to know

Measured 2026-11-28 on an Apple M5 Max and on an x86-64 Linux server (AMD
EPYC-Turin):

<!-- generated:points (docs/bench/2026-11-28/summary.py writes this block; edit the script, not the text) -->

- **A C++ container where libart is a C library.** libart maps byte strings to
  `void*` and iterates through callbacks; `artpp::map` has the `std::map`
  interface, typed keys and values, iterators in both directions,
  `lower_bound` / `upper_bound`, allocator support and stated exception-safety
  guarantees ([what the C++ API adds](https://github.com/gofractally/libartpp#compared-with-other-radix-trees)).
  Point lookups against libart: on the Apple M5 Max 1.14–1.97× faster on all four workloads with both allocators; on the x86-64 server 1.06–1.11× on dictionary words, 0.96–1.05× on clustered strings, 1.44–3.49× on sequential integers and **0.68–0.78× on uniform random integers, which is slower**.
- **Faster than unodb**, the other general-purpose C++ ART, on both machines:
  on random 32-byte keys, 10M of them, lookups are 4.76–4.77× (M5) and 4.24–4.36× (x86) faster, inserts 2.94–4.01× (M5) and 2.16–3.49× (x86), ordered scans 11.71–12.38× (M5) and 5.18–5.62× (x86) and `lower_bound` 4.58–4.90× (M5) and 1.94–2.04× (x86); the ranges cover both allocators.
- **More general than the other C++ ARTs.** art_map cannot hold a key longer
  than 16 bytes, so it has no string keys. unodb requires that no key be a
  prefix of another (its text keys go through an encoder that truncates and
  pads them) and stores values that are byte spans or trivially copyable.
  `artpp::map` takes byte strings of any content up to 65535 bytes, integers
  and any type with a `key_codec`, and stores any move-constructible C++
  value ([details](https://github.com/gofractally/libartpp#compared-with-other-radix-trees)). There is no current measurement
  against art_map, so no speed claim is made against it.
- **It can live in a file.** With the bundled `line_pool` the map is stored in
  a file and reopened without a rebuild. Measured on both machines:
  against `boost::multi_index_container` with one ordered index in a Boost.Interprocess mapped file, on the four workloads of the main suite, lookups are 2.63–16.99× faster on the M5 and 2.63–31.63× on the x86-64 server, inserts 2.16–22.03× and 2.41–14.93×, `lower_bound` 1.03–4.92× and 1.30–5.14×. Boost reopens a store sooner (49–66 µs to the first lookup against artpp's 130–146 µs on the M5; 30–61 µs against 39–78 µs on the x86-64 server), closes it sooner, and needs fewer bytes per key on dictionary words and uniform integers (84.79–84.90 against 80.00–80.01 B/key; 66.88–66.97 against 56.00–64.00 B/key), where artpp needs fewer on clustered strings and sequential integers (66.37–66.39 against 80.00 B/key; 26.17 against 56.00–64.00 B/key). Boost.MultiIndex holds several indexes over one element, which artpp does not.

Against the comparison-based maps, point lookups are 1.72–3.13× `absl::btree_map` and 2.15–6.83× `std::map` on the M5, and 0.87–3.47× and 1.79–8.05× on the x86-64 server (below 1 is slower: uniform random integers with `std::allocator`).
Where artpp is slower: on the x86-64 server, lookups of uniform random integers (0.68–0.78× libart) and misses on clustered, uniform and sequential keys (0.49–0.87× libart); on both machines, inserts of dictionary words (0.51–0.87× libart), `lower_bound` and erase on uniform random integers (0.49–0.89× and 0.37–0.92× `absl::btree_map`), and ordered scans in the default mode, which are slower than `absl::btree_map`'s in 16 of 16 cells (0.05–0.69×). The tables under [Performance](https://github.com/gofractally/libartpp#performance) show every
cell, including these.

<!-- /generated:points -->

## Benchmarks on two machines

<!-- generated:tables (docs/bench/2026-11-28/summary.py writes this block; edit the script, not the text) -->

Point lookups (present keys). `ns` is artpp's median time over 7 runs; the
ratio columns are how many times faster artpp is (below 1 is slower). M5 =
Apple M5 Max, macOS 26.3, Apple clang 17, `-O3`; x86 = AMD EPYC-Turin virtual machine (16 vCPUs), x86-64 Linux, clang++ 20, libstdc++ 15, `-O3`, pinned to one core.

| workload | allocator | M5 ns | M5 vs libart | M5 vs `absl::btree_map` | x86 ns | x86 vs libart | x86 vs `absl::btree_map` |
|---|---|---|---|---|---|---|---|
| dictionary words | `line_pool` | 110 | 1.14× | 1.80× | 87.8 | 1.11× | 2.42× |
|  | `std::allocator` | 111 | 1.14× | 1.72× | 91.7 | 1.06× | 2.33× |
| clustered strings | `line_pool` | 129 | 1.35× | 2.42× | 320 | 1.05× | 3.02× |
|  | `std::allocator` | 129 | 1.34× | 2.37× | 351 | 0.96× | 2.80× |
| uniform `u64` | `line_pool` | 41.5 | 1.27× | 2.20× | 107 | 0.78× | 1.02× |
|  | `std::allocator` | 43.2 | 1.24× | 2.13× | 127 | 0.68× | 0.87× |
| sequential `u64` | `line_pool` | 24.4 | 1.97× | 3.13× | 28.3 | 3.49× | 3.47× |
|  | `std::allocator` | 33.1 | 1.44× | 2.40× | 69.1 | 1.44× | 1.43× |

Random 32-byte keys, 10M of them, against unodb (minimum over the runs):

| times faster than unodb | M5 `line_pool` | M5 `std::allocator` | x86 `line_pool` | x86 `std::allocator` |
|---|---|---|---|---|
| insert | 4.01× | 2.94× | 3.49× | 2.16× |
| hit | 4.77× | 4.76× | 4.36× | 4.24× |
| scan | 12.38× | 11.71× | 5.18× | 5.62× |
| `lower_bound` | 4.90× | 4.58× | 2.04× | 1.94× |

The README has the other operations (insert, miss, `lower_bound`, scan, erase),
the spread of the runs, bucket mode, the full 32-byte-key table and
`artpp::set`: https://github.com/gofractally/libartpp#performance

<!-- /generated:tables -->

<!-- generated:filebacked (docs/bench/2026-11-28/summary.py writes this block; edit the script, not the text) -->

File-backed: `artpp::map` on a file-backed `line_pool` against
`boost::multi_index_container` (one ordered index) in a Boost.Interprocess
mapped file, the four workloads of the main suite, median of 3 runs
(below 1 is slower):

| times faster than Boost.MultiIndex in a mapped file | M5 dictionary words | M5 clustered strings | M5 uniform `u64` | M5 sequential `u64` | x86 dictionary words | x86 clustered strings | x86 uniform `u64` | x86 sequential `u64` |
|---|---|---|---|---|---|---|---|---|
| insert | 2.16× | 3.08× | 9.32× | 22.03× | 3.35× | 2.41× | 6.05× | 14.93× |
| hit | 2.63× | 4.28× | 12.18× | 16.99× | 2.63× | 2.86× | 4.98× | 31.63× |
| miss | 2.36× | 4.75× | 29.20× | 13.77× | 2.60× | 2.84× | 19.62× | 13.24× |
| `lower_bound` | 1.03× | 2.30× | 4.92× | 4.38× | 1.30× | 1.48× | 3.02× | 5.14× |
| scan | 1.15× | 5.74× | 6.14× | 4.81× | 1.11× | 4.17× | 2.49× | 3.50× |
| hit after reopen | 2.48× | 4.73× | 12.74× | 19.44× | 2.61× | 2.88× | 5.83× | 30.97× |
| erase (after reopen) | 2.70× | 4.29× | 7.55× | 12.28× | 3.75× | 2.88× | 4.32× | 13.74× |

In short: against `boost::multi_index_container` with one ordered index in a Boost.Interprocess mapped file, on the four workloads of the main suite, lookups are 2.63–16.99× faster on the M5 and 2.63–31.63× on the x86-64 server, inserts 2.16–22.03× and 2.41–14.93×, `lower_bound` 1.03–4.92× and 1.30–5.14×. Boost reopens a store sooner (49–66 µs to the first lookup against artpp's 130–146 µs on the M5; 30–61 µs against 39–78 µs on the x86-64 server), closes it sooner, and needs fewer bytes per key on dictionary words and uniform integers (84.79–84.90 against 80.00–80.01 B/key; 66.88–66.97 against 56.00–64.00 B/key), where artpp needs fewer on clustered strings and sequential integers (66.37–66.39 against 80.00 B/key; 26.17 against 56.00–64.00 B/key). Boost.MultiIndex holds several indexes over one element, which artpp does not. The README has
the durability, reopen and space tables.

<!-- /generated:filebacked -->

The cause of the difference between the two machines on uniform random
integers is not yet known. Huge pages were tried on the x86-64 server and did
not help.

## Known limits

- **Persistence is clean-close only.** A file-backed `line_pool` store
  survives a clean close and reopen. There is no write-ahead log and no crash
  durability: a store that was modified after its last `checkpoint()` is
  refused on the next open (`artpp::store_dirty`), not recovered.
- **The store format is specific to the library version.** A store is only
  guaranteed to open with the version that wrote it. An incompatible store is
  refused, not migrated.
- **GCC and Clang only.** MSVC is not supported.
- **64-bit little-endian targets only** (statically asserted), with 48-bit
  virtual addresses for the default handle; `line_pool` needs a POSIX system.
- **`lower_bound` and iterators can still run at two speeds.** `find(key,
  out)` and `contains(key)` are inlined into their caller, which removed an
  effect where a lookup ran at about half speed depending on the register
  allocation of the calling loop (issue #20). `lower_bound` and the iterators
  are out-of-line functions, so a caller's loop that accumulates their results
  in a register can still land in the slow state. If such a loop is hot,
  measure it.
- Keys are at most 65535 encoded bytes; the container is move-only; thread
  safety is that of a standard container.

The README sections
[Limits and guarantees](https://github.com/gofractally/libartpp#limits-and-guarantees)
and
[What is not guaranteed](https://github.com/gofractally/libartpp#what-is-not-guaranteed)
have the full statements, and
[CHANGELOG.md](https://github.com/gofractally/libartpp/blob/main/CHANGELOG.md)
has everything that changed before this release.

## Building

```sh
cmake -B build && cmake --build build -j && ctest --test-dir build
```

To use it, copy `include/artpp`, or link `artpp::artpp` through
`FetchContent`, `add_subdirectory` or `find_package(artpp 0.1 REQUIRED)`.

## Running the benchmarks and the gate

```sh
cmake -B build -DARTPP_BENCHMARKS=ON && cmake --build build -j
./build/bin/artpp_bench                  # the main suite; [N] [scan_reps] [csv_path] [contestants]
./build/bin/artpp_bench_buffer 10000000  # 32-byte keys
./build/bin/artpp_ordered_bench          # artpp::set against absl::btree_set and std::set
./build/bin/artpp_bench_filebacked 1000000 5 out.csv /path/on/a/real/disk   # needs the Boost headers
```

unodb is not vendored; `bench/bench_buffer_unodb.cpp` says in its header how to
build it against a unodb checkout. Run benchmarks alone on a quiet machine.

The regression gate compares the working tree with a baseline commit on the
main suite, with interleaved runs and paired ratios. It is required before a
change to `map.hpp` or `pool.hpp` (see `CONTRIBUTING.md`):

```sh
tools/perf_gate.py                     # against the default baselines
tools/perf_gate.py --baseline <rev>    # against any commit
```

The published numbers, the raw output of every run and the script that turns
one into the other are in
[docs/bench/2026-11-28](https://github.com/gofractally/libartpp/tree/main/docs/bench/2026-11-28):

```sh
python3 docs/bench/2026-11-28/summary.py           # regenerate the CSVs, charts and tables
python3 docs/bench/2026-11-28/summary.py --check   # verify that the documents match the data
```
