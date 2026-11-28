#!/usr/bin/env python3
"""The published 0.1.0 benchmark numbers, regenerated from the raw runs beside this file.

    python3 docs/bench/2026-11-28/summary.py            # write everything, print the tables
    python3 docs/bench/2026-11-28/summary.py --check    # write nothing; fail if anything is stale

Writes:
  docs/results-m5.csv, docs/results-x86.csv   median per cell of the main suite
                                              (contestant,workload,op,n,ns_per_op)
  docs/charts/*.svg, docs/charts/x86/*.svg    via docs/gen_charts.py, from those two files
  the generated blocks of README.md, docs/index.html and docs/RELEASE-0.1.0.md: everything
  between `<!-- generated:NAME ... -->` and `<!-- /generated:NAME -->`. Every benchmark
  number in those three documents is inside such a block; edit the text here, not there.

--check also verifies that every relative link and image in the three documents exists.
The statistics are described in benchdata.py. The qualitative words in the generated
sentences ("slower", "on all four workloads") are guarded by assertions below, so a new
data set that contradicts a sentence stops the script instead of producing a false one.
"""
from __future__ import annotations

import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchdata import (BTREE, BUCKETS, BUF_COLS, BUF_POOL, BUF_STD, HERE, LIBART, MACHINE_LONG,  # noqa: E402
                       MACHINE_NAME, MACHINES, OPS, POOL, SET_NAME, SET_WORKLOADS, SETS, STD,
                       STDMAP, UNODB, WORKLOAD_NAME, WORKLOADS, Buffer, Main, Ordered,
                       load_average_note, FB_ARTPP, FB_BIPMAP, FB_BMI, FB_MEMORY, FB_OPS, FileBacked)

ROOT = HERE.parents[2]
DOCS = ROOT / "docs"
DATE = "2026-11-28"
RELEASE_CODE = "390e25c"
SELF = "docs/bench/2026-11-28/summary.py"
REPO = "https://github.com/gofractally/libartpp"

M = {m: Main(m) for m in MACHINES}
B = {m: Buffer(m) for m in MACHINES}
S = {m: Ordered(m) for m in MACHINES}
F = {m: FileBacked(m) for m in MACHINES}
ALLOC = {POOL: "`line_pool`", STD: "`std::allocator`", BUCKETS: "`line_pool`, `mode::buckets`"}
BASE_NAME = {LIBART: "libart", BTREE: "`absl::btree_map`", STDMAP: "`std::map`"}
OP_LONG = {"insert": "Inserts", "hit": "Lookups (hit)", "miss": "Misses",
           "lbound": "`lower_bound`", "scan": "Ordered scans", "erase": "Erases"}
RADIX = (POOL, STD)


# ── formatting ──────────────────────────────────────────────────────────────────────────
def f_ns(v: float) -> str:
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}"


def f_x(v: float) -> str:
    return f"{v:.2f}×"


def f_range(values, unit: str = "×") -> str:
    lo, hi = min(values), max(values)
    return f"{lo:.2f}{unit}" if f"{lo:.2f}" == f"{hi:.2f}" else f"{lo:.2f}–{hi:.2f}{unit}"


def slower(v: float) -> bool:
    """Slower as printed: below 1 after rounding to the two decimals shown."""
    return round(v, 2) < 1.0


def cell_ns(m: str, c: str, w: str, o: str) -> str:
    sp = M[m].ns_spread(c, w, o)
    s = f_ns(M[m].ns(c, w, o))
    return s + (f" ({f_ns(sp[0])}–{f_ns(sp[1])})" if sp else "")


def cell_x(m: str, base: str, c: str, w: str, o: str, spread: bool = True) -> str:
    if not M[m].has(base, w, o):
        return "n/a"
    sp = M[m].ratio_spread(base, c, w, o) if spread else None
    s = f_x(M[m].ratio(base, c, w, o))
    return s + (f" ({sp[0]:.2f}–{sp[1]:.2f})" if sp else "")


def md_table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def to_html(md: str) -> str:
    """The inline Markdown used in the generated text: `code`, **bold**, [text](url)."""
    s = html.escape(md, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def html_table(head: list[str], rows: list[list[str]], indent: str = "  ") -> str:
    out = [f"{indent}<table>",
           f"{indent}  <tr>" + "".join(f"<th>{to_html(h)}</th>" for h in head) + "</tr>"]
    for r in rows:
        out.append(f"{indent}  <tr>" + "".join(f"<td>{to_html(c)}</td>" for c in r) + "</tr>")
    out.append(f"{indent}</table>")
    return "\n".join(out)


# ── derived figures used in sentences ───────────────────────────────────────────────────
def ratios(m: str, base: str, op: str, workloads=WORKLOADS, contestants=RADIX) -> list[float]:
    return [M[m].ratio(base, c, w, op) for w in workloads for c in contestants
            if M[m].has(base, w, op)]


def behind(m: str, base: str, op: str, contestants=RADIX) -> str:
    """The cells of one machine where artpp is slower than `base`, or 'none'."""
    out = []
    for w in WORKLOADS:
        if not M[m].has(base, w, op):
            continue
        parts = [f"{f_x(M[m].ratio(base, c, w, op))} {ALLOC[c]}" for c in contestants
                 if slower(M[m].ratio(base, c, w, op))]
        if parts:
            out.append(f"{WORKLOAD_NAME[w]} ({', '.join(parts)})")
    return "; ".join(out) if out else "none"


def behind_bullet(base: str, op: str) -> str:
    return (f"- {OP_LONG[op]} against {BASE_NAME[base]}: "
            + "; ".join(f"{MACHINE_NAME[m]}: {behind(m, base, op)}" for m in MACHINES) + ".")


def count_behind(base: str, op: str) -> tuple[int, int]:
    v = [r for m in MACHINES for r in ratios(m, base, op)]
    return sum(slower(r) for r in v), len(v)


def unodb_range(m: str, col: str) -> str:
    return f_range([B[m].ratio(UNODB, c, col) for c in (BUF_POOL, BUF_STD)])


def set_find_ratio(m: str, w: str, other: str) -> float:
    return S[m].find[(w, other)] / S[m].find[(w, "artpp::set")]


def runs_phrase(kind: str) -> str:
    n = {m: len(getattr(B[m], "files") if kind == "buffer" else S[m].files) for m in MACHINES}
    return f"{n['m5']} on the M5, {n['x86']} on the x86 server"


def count_k(n: int) -> str:
    return f"{n / 1e6:.0f}M" if n >= 1_000_000 else f"{n / 1e3:.0f}k"


def workloads_sentence() -> str:
    n = {m: {w: M[m].n[(POOL, w, "hit")] for w in WORKLOADS} for m in MACHINES}
    for w in ("clustered", "uniform", "sequential"):
        assert n["m5"][w] == n["x86"][w]
    assert n["m5"]["dict"] != n["x86"]["dict"]
    return (f"Workloads: dictionary words (each machine's own `/usr/share/dict/words`: "
            f"{count_k(n['m5']['dict'])} words on the M5, {count_k(n['x86']['dict'])} on the x86 "
            f"server, so the dictionary rows compare the contestants on one machine and not the "
            f"two machines with each other), {count_k(n['m5']['clustered'])} clustered strings, "
            f"{count_k(n['m5']['uniform'])} uniform random and {count_k(n['m5']['sequential'])} "
            f"sequential `uint64_t`")


# ── assertions behind the qualitative words ─────────────────────────────────────────────
def check_wording() -> None:
    # "on the M5 ... faster on all four workloads with both allocators"
    assert not any(slower(r) for r in ratios("m5", LIBART, "hit"))
    # x86: ahead on sequential, behind on uniform, both allocators
    assert not any(slower(r) for r in ratios("x86", LIBART, "hit", ("sequential",)))
    assert all(slower(r) for r in ratios("x86", LIBART, "hit", ("uniform",)))
    # x86 misses: behind on clustered, uniform and sequential; M5 misses: never behind
    for w in ("clustered", "uniform", "sequential"):
        assert all(slower(r) for r in ratios("x86", LIBART, "miss", (w,)))
    assert not any(slower(r) for r in ratios("x86", LIBART, "miss", ("dict",)))
    assert not any(slower(r) for r in ratios("m5", LIBART, "miss"))
    # dictionary inserts: behind libart on both machines with both allocators
    for m in MACHINES:
        assert all(slower(r) for r in ratios(m, LIBART, "insert", ("dict",)))
        # sequential inserts: ahead of libart
        assert not any(slower(r) for r in ratios(m, LIBART, "insert", ("sequential",)))
        # default-mode scans: behind absl::btree_map in every cell
        assert all(slower(r) for r in ratios(m, BTREE, "scan"))
        # unodb: artpp ahead on every operation with both allocators
        for col in BUF_COLS:
            for c in (BUF_POOL, BUF_STD):
                assert B[m].ratio(UNODB, c, col) > 1.0
        # the set finds faster than both comparison sets on every key set
        for w in SET_WORKLOADS:
            for other in SETS[1:]:
                assert set_find_ratio(m, w, other) > 1.0
        # std::map lookups: never ahead of artpp
        assert not any(slower(r) for r in ratios(m, STDMAP, "hit"))
    # 32-byte lookups against libart: ahead on the M5, behind on x86, both allocators
    for c in (BUF_POOL, BUF_STD):
        assert B["m5"].ratio("libart", c, "hit") > 1.0 > B["x86"].ratio("libart", c, "hit")
    # absl::btree_map lookups: never ahead on the M5
    assert not any(slower(r) for r in ratios("m5", BTREE, "hit"))
    # line_pool against std::allocator on M5 uniform lookups: not slower
    assert not slower(M["m5"].ratio(STD, POOL, "uniform", "hit"))


# ── the three points, and the sentence about where artpp loses ──────────────────────────
def libart_lookup_sentence() -> str:
    x = {w: f_range(ratios("x86", LIBART, "hit", (w,))) for w in WORKLOADS}
    return (f"Point lookups against libart: on the Apple M5 Max "
            f"{f_range(ratios('m5', LIBART, 'hit'))} faster on all four workloads with both "
            f"allocators; on the x86-64 server {x['dict']} on dictionary words, "
            f"{x['clustered']} on clustered strings, {x['sequential']} on sequential "
            f"integers and **{x['uniform']} on uniform random integers, which is slower**")


def unodb_sentence() -> str:
    def both(col: str) -> str:
        return f"{unodb_range('m5', col)} (M5) and {unodb_range('x86', col)} (x86)"
    return (f"on random 32-byte keys, {B['m5'].n // 1_000_000}M of them, lookups are "
            f"{both('hit')} faster, inserts {both('insert')}, ordered scans {both('scan')} "
            f"and `lower_bound` {both('lbound')}; the ranges cover both allocators")


def losses_sentence() -> str:
    s_n, s_all = count_behind(BTREE, "scan")
    scans = [r for m in MACHINES for r in ratios(m, BTREE, "scan")]
    x86_miss = [r for w in ("clustered", "uniform", "sequential")
                for r in ratios("x86", LIBART, "miss", (w,))]
    dict_ins = [r for m in MACHINES for r in ratios(m, LIBART, "insert", ("dict",))]
    uni_lb = [r for m in MACHINES for r in ratios(m, BTREE, "lbound", ("uniform",))]
    uni_er = [r for m in MACHINES for r in ratios(m, BTREE, "erase", ("uniform",))]
    assert all(slower(r) for r in uni_lb + uni_er)
    return (f"Where artpp is slower: on the x86-64 server, lookups of uniform random "
            f"integers ({f_range(ratios('x86', LIBART, 'hit', ('uniform',)))} libart) and "
            f"misses on clustered, uniform and sequential keys ({f_range(x86_miss)} libart); "
            f"on both machines, inserts of dictionary words ({f_range(dict_ins)} libart), "
            f"`lower_bound` and erase on uniform random integers ({f_range(uni_lb)} and "
            f"{f_range(uni_er)} `absl::btree_map`), "
            f"and ordered scans in the default mode, which are slower than "
            f"`absl::btree_map`'s in {s_n} of {s_all} cells ({f_range(scans)})")


def compare_maps_sentence() -> str:
    return (f"Against the comparison-based maps, point lookups are "
            f"{f_range(ratios('m5', BTREE, 'hit'))} `absl::btree_map` and "
            f"{f_range(ratios('m5', STDMAP, 'hit'))} `std::map` on the M5, and "
            f"{f_range(ratios('x86', BTREE, 'hit'))} and "
            f"{f_range(ratios('x86', STDMAP, 'hit'))} on the x86-64 server "
            f"(below 1 is slower: uniform random integers with `std::allocator`)")


def three_points(link_compare: str, link_perf: str, fb_where: str = "under [File-backed](#file-backed-against-boostmultiindex-in-a-mapped-file)") -> str:
    assert slower(M["x86"].ratio(BTREE, STD, "uniform", "hit"))
    assert sum(slower(r) for r in ratios("x86", BTREE, "hit")) == 1
    return f"""\
- **A C++ container where libart is a C library.** libart maps byte strings to
  `void*` and iterates through callbacks; `artpp::map` has the `std::map`
  interface, typed keys and values, iterators in both directions,
  `lower_bound` / `upper_bound`, allocator support and stated exception-safety
  guarantees ([what the C++ API adds]({link_compare})).
  {libart_lookup_sentence()}.
- **Faster than unodb**, the other general-purpose C++ ART, on both machines:
  {unodb_sentence()}.
- **More general than the other C++ ARTs.** art_map cannot hold a key longer
  than 16 bytes, so it has no string keys. unodb requires that no key be a
  prefix of another (its text keys go through an encoder that truncates and
  pads them) and stores values that are byte spans or trivially copyable.
  `artpp::map` takes byte strings of any content up to 65535 bytes, integers
  and any type with a `key_codec`, and stores any move-constructible C++
  value ([details]({link_compare})). There is no current measurement
  against art_map, so no speed claim is made against it.
- **It can live in a file.** With the bundled `line_pool` the map is stored in
  a file and reopened without a rebuild. Measured {fb_where}:
  {fb_point()}.

{compare_maps_sentence()}.
{losses_sentence()}. The tables under [Performance]({link_perf}) show every
cell, including these."""


# ── README blocks ───────────────────────────────────────────────────────────────────────
def readme_intro() -> str:
    return (f"**Release 0.1.0, measured {DATE} on an Apple M5 Max and on an x86-64 Linux "
            f"server (AMD EPYC-Turin):**\n\n"
            + three_points("#compared-with-other-radix-trees", "#performance"))


def method_text() -> str:
    n_main = {m: len(M[m].files) for m in MACHINES}
    assert n_main["m5"] == n_main["x86"]
    return f"""\
Measured {DATE} on the release code ({RELEASE_CODE}), on two machines:

- **M5**: {MACHINE_LONG['m5']}. The machine was in use: load averages were
  {load_average_note()}.
- **x86**: {MACHINE_LONG['x86']}; load average under 2.5.

The main suite (`artpp_bench`) ran {n_main['m5']} times on each machine. An absolute
time is the **median** of the {n_main['m5']} runs; a "times faster" figure is the
**median of the per-run ratios** (baseline time / artpp time, both from the same
run). Above 1 is faster than the baseline, below 1 is slower. Where the runs
differ by more than 10 % of the median, the range over the runs follows in
parentheses. The 32-byte-key and set benchmarks ran fewer times
({runs_phrase('buffer')}) and report the **minimum** over the runs, because one
M5 run started under a load average of 44.

The raw output of every run is in [docs/bench/{DATE}](docs/bench/{DATE}); the
medians are [docs/results-m5.csv](docs/results-m5.csv) and
[docs/results-x86.csv](docs/results-x86.csv); `python3 {SELF}`
regenerates those files, the charts on the website and every table and figure
in this section from the raw output. {workloads_sentence()}."""


def hit_table(spread: bool = True, stdmap: bool = True) -> tuple[list[str], list[list[str]]]:
    bases = (LIBART, BTREE, STDMAP) if stdmap else (LIBART, BTREE)
    head = ["workload", "allocator"]
    for m in MACHINES:
        tag = "M5" if m == "m5" else "x86"
        head += [f"{tag} ns"] + [f"{tag} vs {BASE_NAME[b]}" for b in bases]
    rows = []
    for w in WORKLOADS:
        for c in RADIX:
            r = [WORKLOAD_NAME[w] if c == POOL else "", ALLOC[c]]
            for m in MACHINES:
                r.append(cell_ns(m, c, w, "hit") if spread else f_ns(M[m].ns(c, w, "hit")))
                r += [cell_x(m, b, c, w, "hit", spread) for b in bases]
            rows.append(r)
    return head, rows


def readme_hit() -> str:
    pu = {m: f_x(M[m].ratio(STD, POOL, "uniform", "hit")) for m in MACHINES}
    for m in MACHINES:
        assert not slower(M[m].ratio(STD, POOL, "uniform", "hit"))
    return f"""\
Point lookups of present keys, in random order. `ns` is artpp's time per lookup;
the other columns say how many times faster artpp is than each baseline.

{md_table(*hit_table())}

Where artpp is slower (every cell below 1 in the table):

{behind_bullet(LIBART, 'hit')}
{behind_bullet(BTREE, 'hit')}
{behind_bullet(STDMAP, 'hit')}

On the x86-64 server artpp is slower than libart on uniform random integers and
about level with it on the two string workloads; on the M5 it is faster in
every row. The cause of the difference between the machines is not yet known
(huge pages were tried on the x86-64 server and did not help). On uniform
random integers `line_pool` lookups run at {pu['m5']} the speed of the
`std::allocator` map on the M5 and {pu['x86']} on the x86-64 server: `line_pool` is
not slower on uniform keys on either machine."""


def ops_table(m: str) -> tuple[list[str], list[list[str]]]:
    head = ["op", "workload", "`line_pool` ns", "vs libart", "vs `absl::btree_map`",
            "`std::allocator` ns", "vs libart", "vs `absl::btree_map`"]
    rows = []
    for o in OPS:
        if o == "hit":
            continue
        for w in WORKLOADS:
            r = [OP_LONG[o].lower() if w == WORKLOADS[0] else "", WORKLOAD_NAME[w]]
            for c in RADIX:
                r += [cell_ns(m, c, w, o), cell_x(m, LIBART, c, w, o), cell_x(m, BTREE, c, w, o)]
            rows.append(r)
    return head, rows


def readme_ops() -> str:
    out = ["""\
The other operations, per machine. `ns` is artpp's time per operation (per
element for scans); the ratio columns say how many times faster artpp is.
libart has no `lower_bound`. Scans are full in-order traversals (artpp through
`for_each_value`, libart through `art_iter`, the other two through their
iterators); erase removes every other key."""]
    for m in MACHINES:
        out += ["", f"**{MACHINE_NAME[m]}**", "", md_table(*ops_table(m))]
    out += ["", "Where artpp is slower (every cell below 1 in the two tables):", ""]
    for o in OPS:
        if o == "hit":
            continue
        for b in (LIBART, BTREE):
            if o == "lbound" and b == LIBART:
                continue
            out.append(behind_bullet(b, o))
    pool_ins = {m: f_range([M[m].ratio(STD, POOL, w, "insert") for w in WORKLOADS]) for m in MACHINES}
    pool_hit = {m: f_range([M[m].ratio(STD, POOL, w, "hit") for w in WORKLOADS]) for m in MACHINES}
    out += ["", f"""\
In short: artpp inserts dictionary words more slowly than libart on both
machines, and its default-mode scans are slower than `absl::btree_map`'s in
every cell; integer inserts with `line_pool` are faster than libart's on both
machines. The same tree on `line_pool` instead of `std::allocator` inserts
{pool_ins['m5']} as fast on the M5 and {pool_ins['x86']} on the x86-64 server, and
looks up {pool_hit['m5']} and {pool_hit['x86']} as fast."""]
    for m in MACHINES:
        assert not any(slower(M[m].ratio(LIBART, POOL, w, "insert")) for w in ("uniform", "sequential"))
    return "\n".join(out)


def buckets_table() -> tuple[list[str], list[list[str]]]:
    head = ["workload", "machine", "hit ns", "vs default mode", "vs libart",
            "scan ns/element", "vs default mode", "vs `absl::btree_map`"]
    rows = []
    for w in WORKLOADS:
        for m in MACHINES:
            rows.append([WORKLOAD_NAME[w] if m == "m5" else "", "M5" if m == "m5" else "x86",
                         cell_ns(m, BUCKETS, w, "hit"), cell_x(m, POOL, BUCKETS, w, "hit"),
                         cell_x(m, LIBART, BUCKETS, w, "hit"),
                         cell_ns(m, BUCKETS, w, "scan"), cell_x(m, POOL, BUCKETS, w, "scan"),
                         cell_x(m, BTREE, BUCKETS, w, "scan")])
    return head, rows


def readme_buckets() -> str:
    for m in MACHINES:  # the sentence below
        assert not slower(M[m].ratio(POOL, BUCKETS, "dict", "hit"))
        assert not slower(M[m].ratio(BTREE, BUCKETS, "clustered", "scan"))
        assert slower(M[m].ratio(BTREE, BUCKETS, "dict", "scan"))
        for o in ("hit", "scan"):
            assert slower(M[m].ratio(POOL, BUCKETS, "sequential", o))
        # the Modes table of the README: clustered strings scan faster, look up more slowly
        assert slower(M[m].ratio(POOL, BUCKETS, "clustered", "hit"))
        assert not slower(M[m].ratio(POOL, BUCKETS, "clustered", "scan"))
        assert not slower(M[m].ratio(POOL, BUCKETS, "dict", "scan"))
    d_hit = f_range([M[m].ratio(POOL, BUCKETS, "dict", "hit") for m in MACHINES])
    d_scan = f_range([M[m].ratio(POOL, BUCKETS, "dict", "scan") for m in MACHINES])
    c_scan = f_range([M[m].ratio(BTREE, BUCKETS, "clustered", "scan") for m in MACHINES])
    return f"""\
`mode::buckets` on the `line_pool`, against the default mode on the same
allocator ("vs default mode": above 1 means buckets are faster) and against the
baselines:

{md_table(*buckets_table())}

On dictionary words, on both machines, bucket mode looks up {d_hit} as fast as
the default mode and scans {d_scan} as fast; on clustered strings its scans are
{c_scan} `absl::btree_map`'s. On dictionary words its scans are still slower
than `absl::btree_map`'s, and on sequential integers bucket mode is slower than
the default mode at both lookups and scans."""


BUF_ORDER = (BUF_POOL, BUF_STD, "libart", UNODB, "absl::btree_map", "std::map", "std::unordered_map")
BUF_HEAD = {"insert": "insert", "hit": "hit", "scan": "scan", "lbound": "`lower_bound`"}


def buffer_table() -> tuple[list[str], list[list[str]]]:
    head = ["ns per op"] + [f"{'M5' if m == 'm5' else 'x86'} {BUF_HEAD[c]}"
                            for m in MACHINES for c in BUF_COLS]
    rows = []
    for name in BUF_ORDER:
        r = [f"`{name}`" if name not in ("libart", UNODB) else name]
        for m in MACHINES:
            for c in BUF_COLS:
                v = B[m].ns(name, c)
                r.append("n/a" if v is None else (f"{v:.2f}" if c == "scan" else f"{v:.1f}"))
        rows.append(r)
    return head, rows


def buffer_ratio_table(bases=(UNODB, "libart", "absl::btree_map", "std::map", "std::unordered_map")
                       ) -> tuple[list[str], list[list[str]]]:
    head = ["artpp allocator", "times faster than"] + [
        f"{'M5' if m == 'm5' else 'x86'} {BUF_HEAD[c]}" for m in MACHINES for c in BUF_COLS]
    rows = []
    for c_art, label in ((BUF_POOL, "`line_pool`"), (BUF_STD, "`std::allocator`")):
        for i, base in enumerate(bases):
            r = [label if i == 0 else "", base if base in ("libart", UNODB) else f"`{base}`"]
            for m in MACHINES:
                for c in BUF_COLS:
                    r.append("n/a" if B[m].ns(base, c) is None else f_x(B[m].ratio(base, c_art, c)))
            rows.append(r)
    return head, rows


def readme_buffer() -> str:
    n = B["m5"].n
    assert n == B["x86"].n
    lib = {m: f_range([B[m].ratio("libart", c, "hit") for c in (BUF_POOL, BUF_STD)]) for m in MACHINES}
    bt_scan = {m: f_range([B[m].ratio("absl::btree_map", c, "scan") for c in (BUF_POOL, BUF_STD)])
               for m in MACHINES}
    for m in MACHINES:
        for c in (BUF_POOL, BUF_STD):
            assert B[m].ratio("absl::btree_map", c, "scan") < 1.0
            assert B[m].ratio("libart", c, "scan") < 1.0
    return f"""\
Random 32-byte keys (hashes, UUIDs, composite keys), {n // 1_000_000}M of them, each
container built and measured on its own (`bench/bench_buffer.cpp`; unodb on the
identical keys with `bench/bench_buffer_unodb.cpp`, as
`unodb::db<unodb::key_view, std::uint64_t>`). Minimum over the runs
({runs_phrase('buffer')}); scan is per element. art_map is not in the table: the
benchmark source records that it does not compile for a key longer than 16
bytes.

{md_table(*buffer_table())}

How many times faster artpp is on each operation (below 1 is slower):

{md_table(*buffer_ratio_table())}

Against unodb artpp is faster on every operation on both machines: lookups
{unodb_range('m5', 'hit')} (M5) and {unodb_range('x86', 'hit')} (x86), inserts
{unodb_range('m5', 'insert')} and {unodb_range('x86', 'insert')}, ordered scans
{unodb_range('m5', 'scan')} and {unodb_range('x86', 'scan')}, `lower_bound`
{unodb_range('m5', 'lbound')} and {unodb_range('x86', 'lbound')}. Against libart, lookups are
{lib['m5']} on the M5 and {lib['x86']} on the x86-64 server, where artpp is slower.
Ordered scans are slower than libart's and `absl::btree_map`'s on both machines
({bt_scan['m5']} and {bt_scan['x86']} `absl::btree_map`)."""


def set_table() -> tuple[list[str], list[list[str]]]:
    head = ["keys", "machine", "`artpp::set` find ns", "insert ns", "B/key",
            "`absl::btree_set` find ns", "insert ns", "B/key",
            "`std::set` find ns", "insert ns", "B/key"]
    rows = []
    for w in SET_WORKLOADS:
        for m in MACHINES:
            r = [SET_NAME[w] if m == "m5" else "", "M5" if m == "m5" else "x86"]
            for s in SETS:
                find = f"{S[m].find[(w, s)]:.1f}"
                if s != "artpp::set":
                    find += f" ({f_x(set_find_ratio(m, w, s))})"
                r += [find, f"{S[m].insert[(w, s)]:.1f}", f"{S[m].bytes[(w, s)]:.1f}"]
            rows.append(r)
    return head, rows


def readme_set() -> str:
    def rng(m: str, other: str) -> str:
        return f_range([set_find_ratio(m, w, other) for w in SET_WORKLOADS])

    def ins(m: str) -> str:
        return f_range([S[m].insert[(w, "absl::btree_set")] / S[m].insert[(w, "artpp::set")]
                        for w in SET_WORKLOADS])
    n = max(S["m5"].n.values())
    for m in MACHINES:  # "takes more memory on the 16-byte key sets"
        for w in SET_WORKLOADS[:2]:
            assert S[m].bytes[(w, "artpp::set")] > S[m].bytes[(w, "absl::btree_set")]
    return f"""\
{n // 1_000_000}M keys per key set (1.8M for the short keys), `std::allocator` behind a
counting allocator (**not** `line_pool`), find = fastest of 7 passes over a
shuffled all-present probe, insert = build time per key
(`bench/ordered_bench.cpp`). Minimum over the runs ({runs_phrase('ordered')});
the factor in parentheses is how many times faster `artpp::set` finds.

{md_table(*set_table())}

`artpp::set` finds {rng('m5', 'absl::btree_set')} faster than `absl::btree_set` on the M5 and
{rng('x86', 'absl::btree_set')} on the x86-64 server ({rng('m5', 'std::set')} and
{rng('x86', 'std::set')} faster than `std::set`). Building is a different matter: per key,
`artpp::set` inserts {ins('m5')} as fast as `absl::btree_set` on the M5 and
{ins('x86')} on the x86-64 server (below 1 is slower), and it takes more memory on
the 16-byte key sets (the B/key columns). The set has not been measured on the
`line_pool`."""


def readme_compare_libart() -> str:
    def x(m: str, op: str, w: tuple) -> str:
        return f_range(ratios(m, LIBART, op, w))
    strs, ints = ("dict", "clustered"), ("uniform", "sequential")
    return f"""\
Measured against libart ([Performance](#performance), both allocators):
{libart_lookup_sentence()}.
Inserts are {x('m5', 'insert', strs)} (M5) and {x('x86', 'insert', strs)} (x86) libart's speed on
the two string workloads and {x('m5', 'insert', ints)} and {x('x86', 'insert', ints)} on the two
integer workloads; below 1 is slower, and dictionary words are slower on both
machines. On 32-byte keys at {B['m5'].n // 1_000_000}M, lookups are
{f_range([B['m5'].ratio('libart', c, 'hit') for c in (BUF_POOL, BUF_STD)])} libart's speed on the M5 and
{f_range([B['x86'].ratio('libart', c, 'hit') for c in (BUF_POOL, BUF_STD)])} on the x86-64 server."""


def readme_compare_unodb() -> str:
    return f"""\
Measured against unodb ([32-byte keys](#32-byte-keys)): {unodb_sentence()}.
unodb was run single-threaded as `unodb::db`; its concurrent tree was not
measured."""


# ── file-backed: artpp::map on a file-backed line_pool against Boost in a mapped file ────
FB_OP_NAME = {"insert": "insert", "hit": "hit", "miss": "miss", "lbound": "`lower_bound`",
              "scan": "scan", "erase": "erase (after reopen)",
              "rehit_first": "hit after reopen, first pass", "rehit": "hit after reopen"}
TAG = {"m5": "M5", "x86": "x86"}


def fb_x(m: str, w: str, metric: str, base: str = FB_BMI, c: str = FB_ARTPP) -> float:
    return F[m].ratio(base, c, w, metric)


def fb_ops_table() -> tuple[list[str], list[list[str]]]:
    head = ["op", "workload"]
    for m in MACHINES:
        head += [f"{TAG[m]} artpp ns", f"{TAG[m]} Boost.MultiIndex ns", f"{TAG[m]} artpp faster"]
    rows = []
    for o in FB_OPS:
        for w in WORKLOADS:
            r = [FB_OP_NAME[o] if w == WORKLOADS[0] else "", WORKLOAD_NAME[w]]
            for m in MACHINES:
                r += [f_ns(F[m].med(FB_ARTPP, w, o)), f_ns(F[m].med(FB_BMI, w, o)), f_x(fb_x(m, w, o))]
            rows.append(r)
    return head, rows


def us(v: float) -> str:
    return f"{v:.1f}" if v < 10 else f"{v:.0f}"


def us_cell(m: str, c: str, w: str, metric: str) -> str:
    lo, hi = F[m].span(c, w, metric)
    return f"{us(F[m].med(c, w, metric))} ({us(lo)}–{us(hi)})"


def ms_cell(values: list[float]) -> str:
    from statistics import median
    return f"{median(values) / 1e3:.2f} ({min(values) / 1e3:.2f}–{max(values) / 1e3:.2f})"


def fb_persist_table() -> tuple[list[str], list[list[str]]]:
    head = ["workload", "machine", "artpp `checkpoint()` µs", "Boost `flush()` µs",
            "artpp to disk ms", "Boost to disk ms", "artpp close µs", "Boost close µs",
            "artpp reopen µs", "Boost reopen µs"]
    rows = []
    for w in WORKLOADS:
        for m in MACHINES:
            rows.append([WORKLOAD_NAME[w] if m == "m5" else "", TAG[m],
                         us_cell(m, FB_ARTPP, w, "checkpoint"), us_cell(m, FB_BMI, w, "checkpoint"),
                         ms_cell(F[m].to_disk(FB_ARTPP, w)), ms_cell(F[m].to_disk(FB_BMI, w)),
                         us_cell(m, FB_ARTPP, w, "close"), us_cell(m, FB_BMI, w, "close"),
                         us_cell(m, FB_ARTPP, w, "reopen_first_lookup"),
                         us_cell(m, FB_BMI, w, "reopen_first_lookup")])
    return head, rows


def fb_bytes(m: str, c: str, w: str) -> float:
    return F[m].const(c, w, "used_bytes") / F[m].n[w]


def mb(v: float) -> str:
    return f"{v / 2**20:.1f}"


def fb_space_table() -> tuple[list[str], list[list[str]]]:
    head = ["workload", "machine", "keys", "artpp used B/key", "Boost used B/key",
            "artpp files MiB", "artpp on disk MiB", "Boost on disk MiB"]
    rows = []
    for w in WORKLOADS:
        for m in MACHINES:
            rows.append([WORKLOAD_NAME[w] if m == "m5" else "", TAG[m], f"{F[m].n[w]:,}",
                         f"{fb_bytes(m, FB_ARTPP, w):.1f}", f"{fb_bytes(m, FB_BMI, w):.1f}",
                         mb(F[m].med(FB_ARTPP, w, "file_bytes")), mb(F[m].med(FB_ARTPP, w, "disk_bytes")),
                         mb(F[m].med(FB_BMI, w, "disk_bytes"))])
    return head, rows


def fb_reference_table() -> tuple[list[str], list[list[str]]]:
    cs = (FB_ARTPP, FB_MEMORY, FB_BMI, FB_BIPMAP)
    label = {FB_ARTPP: "artpp, file", FB_MEMORY: "artpp, memory", FB_BMI: "Boost.MultiIndex, file",
             FB_BIPMAP: "`boost::interprocess::map`, file"}
    head = ["workload", "machine"] + [f"{o} ns: {label[c]}" for o in ("hit", "insert") for c in cs]
    rows = []
    for w in WORKLOADS:
        for m in MACHINES:
            rows.append([WORKLOAD_NAME[w] if m == "m5" else "", TAG[m]]
                        + [f_ns(F[m].med(c, w, o)) for o in ("hit", "insert") for c in cs])
    return head, rows


def fb_range(m: str, metric: str) -> str:
    return f_range([fb_x(m, w, metric) for w in WORKLOADS])


def fb_losses() -> list[str]:
    """Every cell of the three tables where artpp is behind Boost.MultiIndex."""
    from statistics import median
    out = []
    for o in FB_OPS:
        cells = [f"{TAG[m]} {WORKLOAD_NAME[w]} ({f_x(fb_x(m, w, o))})"
                 for m in MACHINES for w in WORKLOADS if slower(fb_x(m, w, o))]
        if cells:
            out.append(f"- {FB_OP_NAME[o]}: " + ", ".join(cells) + ".")
    bigger = [f"{TAG[m]} {WORKLOAD_NAME[w]} ({fb_bytes(m, FB_ARTPP, w):.1f} against "
              f"{fb_bytes(m, FB_BMI, w):.1f} B/key)"
              for m in MACHINES for w in WORKLOADS if fb_bytes(m, FB_ARTPP, w) > fb_bytes(m, FB_BMI, w)]
    if bigger:
        out.append("- bytes used per key, artpp larger: " + ", ".join(bigger) + ".")
    slow_disk = [f"{TAG[m]} {WORKLOAD_NAME[w]}" for m in MACHINES for w in WORKLOADS
                 if median(F[m].to_disk(FB_ARTPP, w)) > median(F[m].to_disk(FB_BMI, w))]
    if slow_disk:
        out.append("- time to disk, artpp longer: " + ", ".join(slow_disk) + ".")
    slow_close = [f"{TAG[m]} {WORKLOAD_NAME[w]}" for m in MACHINES for w in WORKLOADS
                  if F[m].med(FB_ARTPP, w, "close") > F[m].med(FB_BMI, w, "close")]
    if slow_close:
        out.append("- close, artpp longer: " + ", ".join(slow_close) + ".")
    slow_open = [f"{TAG[m]} {WORKLOAD_NAME[w]}" for m in MACHINES for w in WORKLOADS
                 if F[m].med(FB_ARTPP, w, "reopen_first_lookup") > F[m].med(FB_BMI, w, "reopen_first_lookup")]
    if slow_open:
        out.append("- reopen to first lookup, artpp longer: " + ", ".join(slow_open) + ".")
    return out


def fb_reopen_range(m: str, c: str) -> str:
    v = [F[m].med(c, w, "reopen_first_lookup") for w in WORKLOADS]
    return f"{us(min(v))}–{us(max(v))} µs"


def fb_cost_range(metric: str) -> str:
    """artpp in a file relative to artpp in memory (above 1: the file-backed map is faster)."""
    return f_range([F[m].ratio(FB_MEMORY, FB_ARTPP, w, metric) for m in MACHINES for w in WORKLOADS])


def fb_bytes_pair(w: str) -> str:
    """artpp against Boost bytes per key on one workload, over both machines."""
    a = f_range([fb_bytes(m, FB_ARTPP, w) for m in MACHINES], "")
    b = f_range([fb_bytes(m, FB_BMI, w) for m in MACHINES], "")
    return f"{a} against {b} B/key"


def fb_point() -> str:
    """The sentence for the intro bullets, the release notes and the website."""
    for m in MACHINES:  # "faster on every workload" for these four operations
        for o in ("hit", "insert", "miss", "erase"):
            assert not any(slower(fb_x(m, w, o)) for w in WORKLOADS), (m, o)
        for w in ("dict", "uniform"):  # "needs fewer bytes per key on ..."
            assert fb_bytes(m, FB_BMI, w) < fb_bytes(m, FB_ARTPP, w)
        for w in ("clustered", "sequential"):
            assert fb_bytes(m, FB_BMI, w) > fb_bytes(m, FB_ARTPP, w)
        for w in WORKLOADS:  # "closes it sooner"
            assert F[m].med(FB_ARTPP, w, "close") > F[m].med(FB_BMI, w, "close")
        for w in WORKLOADS:  # "Boost reopens faster"
            assert F[m].med(FB_ARTPP, w, "reopen_first_lookup") > F[m].med(FB_BMI, w, "reopen_first_lookup")
    return (f"against `boost::multi_index_container` with one ordered index in a "
            f"Boost.Interprocess mapped file, on the four workloads of the main suite, lookups "
            f"are {fb_range('m5', 'hit')} faster on the M5 and {fb_range('x86', 'hit')} on the "
            f"x86-64 server, inserts {fb_range('m5', 'insert')} and {fb_range('x86', 'insert')}, "
            f"`lower_bound` {fb_range('m5', 'lbound')} and {fb_range('x86', 'lbound')}. "
            f"Boost reopens a store sooner ({fb_reopen_range('m5', FB_BMI)} to the first lookup "
            f"against artpp's {fb_reopen_range('m5', FB_ARTPP)} on the M5; "
            f"{fb_reopen_range('x86', FB_BMI)} against {fb_reopen_range('x86', FB_ARTPP)} on "
            f"the x86-64 server), closes it sooner, and needs fewer bytes per key on dictionary "
            f"words and uniform integers ({fb_bytes_pair('dict')}; {fb_bytes_pair('uniform')}), "
            f"where artpp needs fewer on clustered strings and sequential integers "
            f"({fb_bytes_pair('clustered')}; {fb_bytes_pair('sequential')}). Boost.MultiIndex holds several indexes over one element, "
            f"which artpp does not")


def fb_method() -> str:
    assert len(F["m5"].files) == len(F["x86"].files)
    assert F["m5"].sso == F["x86"].sso
    return f"""\
`artpp_bench_filebacked` (`bench/bench_filebacked.cpp`) stores the four
workloads of the main suite, the same keys in the same order, in a file with
each contestant, each in its own new directory:

- **artpp**: `artpp::map<Key, uint64_t>` on a file-backed `line_pool`, with the
  documented lifecycle (open, `attach`, `checkpoint()`).
- **Boost.MultiIndex**: `boost::multi_index_container` with one `ordered_unique`
  index, allocated with `boost::interprocess::allocator` in a managed mapped
  file, so elements and index nodes are in the file and linked by `offset_ptr`.
  Boost {F['m5'].boost} on the M5 (Homebrew), {F['x86'].boost} on the x86-64 server.
  The segment is configured without Boost's inter-process mutex
  (`null_mutex_family`), since nothing shares it and artpp takes no lock
  either. String keys are `boost::interprocess::basic_string`, compared
  against a `std::string_view` without constructing a string; keys of up to
  {F['m5'].sso} bytes sit in the string's internal buffer, which is all but
  {F['m5'].long_keys['dict']} (M5) and {F['x86'].long_keys['dict']} (x86) of the dictionary words and every
  clustered key, so Boost makes one allocation per element. The file is
  created at 1 GiB and is sparse (a managed mapped file cannot grow while it is
  mapped).

{len(F['m5'].files)} runs per machine, one process at a time (load averages before the
runs: {', '.join(f'{v:.2f}' for v in F['m5'].loads)} on the M5, {', '.join(f'{v:.2f}' for v in F['x86'].loads)} on the x86-64 server);
times are the median of the runs and "artpp faster" is the median of the
per-run ratios, below 1 meaning slower. The stores were on local disks (APFS
on the M5, ext4 on the x86-64 server). The page cache was warm throughout: the
benchmark reopens a store moments after writing it, so the reopen figures
measure mapping and validation, not reading from disk."""


def readme_filebacked() -> str:
    ops = fb_ops_table()
    return f"""\
{fb_method()}

{md_table(*ops)}

"hit after reopen": the store is closed, reopened in the same process with a
new `line_pool` or a new managed-file object, every key is read back and
checked against its value (all runs passed for both), and the lookup loop runs
again; "first pass" is its first run over the reopened mapping. The erase row
runs on the reopened store, so it is not comparable with the erase row of the
main suite.

Making the data durable, and reopening it. A range in parentheses is the
minimum and maximum over the runs of a one-shot figure:

{md_table(*fb_persist_table())}

- **artpp `checkpoint()`** (the default, `sync_level::none`) records the tree
  in the store's headers through the mapping and forces nothing to disk: the
  store survives the process, not a crash of the machine.
- **Boost `flush()`** is `msync(MS_ASYNC)` (`mapped_region::flush` with its
  default `async = true`): it asks the system to write the mapping back and
  does not wait for it.
- **To disk** is that step plus a synchronous write of the mapping:
  `checkpoint(sync_level::flush)` for artpp, which is `msync(MS_SYNC)` of the
  data and then of the headers; for Boost an `msync(MS_SYNC)` of the whole
  mapping, issued by the benchmark, because the managed file exposes only the
  asynchronous form. Neither is crash consistency.
- **Close** unmaps the store and closes its files (`line_pool::close()` after
  destroying the map; the managed file's destructor).
- **Reopen** is the time from opening the store to the result of the first
  lookup: for artpp the `line_pool` constructor (which validates the store)
  and `attach`; for Boost the managed-file constructor and `find` of the
  container by name.

Space. "Used" is what the contestant has allocated (for artpp the node lines
and terminal units handed out plus the two headers; for Boost the segment size
minus `get_free_memory()`), per key. artpp's two files grow in 4 MB steps;
Boost's 1 GiB file is sparse, so its size on disk is what counts:

{md_table(*fb_space_table())}

For reference, the same artpp map on an anonymous `line_pool` and
`boost::interprocess::map` (the red-black tree map of Boost.Interprocess) in
the same kind of segment. Relative to the map in memory, the file-backed artpp
map looks up at {fb_cost_range('hit')} the speed and inserts at {fb_cost_range('insert')}:

{md_table(*fb_reference_table())}

Where artpp is behind Boost.MultiIndex (every such cell of the tables above):

{chr(10).join(fb_losses())}

In short: {fb_point()}."""


def site_filebacked() -> str:
    return "\n".join([
        para(" ".join(fb_method().split("\n\n")[0].split()) + " " + fb_method().split("\n\n")[-1]),
        html_table(*fb_ops_table()),
        para("Durability and reopening (a range in parentheses is the minimum and maximum over "
             "the runs). artpp's `checkpoint()` records the tree and forces nothing to disk; Boost's "
             "`flush()` is an asynchronous `msync`; \"to disk\" adds a synchronous `msync` for "
             "both; reopen is the time from opening the store to the first lookup's result."),
        html_table(*fb_persist_table()),
        para("Space: bytes allocated per key, and the size on disk."),
        html_table(*fb_space_table()),
        para("Where artpp is behind Boost.MultiIndex:"),
        bullets_html(fb_losses()),
        para(f"In short: {fb_point()}.")])


def release_filebacked() -> str:
    head = ["times faster than Boost.MultiIndex in a mapped file"] + [
        f"{TAG[m]} {WORKLOAD_NAME[w]}" for m in MACHINES for w in WORKLOADS]
    rows = [[FB_OP_NAME[o]] + [f_x(fb_x(m, w, o)) for m in MACHINES for w in WORKLOADS]
            for o in ("insert", "hit", "miss", "lbound", "scan", "rehit", "erase")]
    return f"""\
File-backed: `artpp::map` on a file-backed `line_pool` against
`boost::multi_index_container` (one ordered index) in a Boost.Interprocess
mapped file, the four workloads of the main suite, median of {len(F['m5'].files)} runs
(below 1 is slower):

{md_table(head, rows)}

In short: {fb_point()}. The README has
the durability, reopen and space tables."""



# ── website blocks ──────────────────────────────────────────────────────────────────────
CHART_TITLE = {"hit": "Point lookup latency", "lbound": "lower_bound latency",
               "insert": "Insert latency", "scan": "Ordered scan, ns per element"}
CHART_ORDER = (POOL, BUCKETS, STD, LIBART, BTREE, STDMAP)


def chart_alt(m: str, w: str, o: str) -> str:
    parts = []
    for c in CHART_ORDER:
        name = "artpp::map (line_pool)" if c == POOL else c
        if M[m].has(c, w, o):
            parts.append(f"{name} {f_ns(M[m].ns(c, w, o))}")
        elif o == "lbound":
            parts.append(f"{name} unsupported")
    alt = (f"{CHART_TITLE[o]}, {WORKLOAD_NAME[w].replace('`', '')}, {MACHINE_NAME[m]}, "
           f"median ns: " + ", ".join(parts))
    return html.escape(alt, quote=True)


def figs(o: str) -> str:
    out = ['  <div class="figs">']
    for w in WORKLOADS:
        for m in MACHINES:
            src = f"charts/{w}_{o}.svg" if m == "m5" else f"charts/x86/{w}_{o}.svg"
            out.append(f'    <div class="fig"><img loading="lazy" src="{src}" '
                       f'alt="{chart_alt(m, w, o)}"></div>')
    out.append("  </div>")
    return "\n".join(out)


def para(md: str, cls: str = "method") -> str:
    return f'  <p class="{cls}">\n    ' + to_html(" ".join(md.split())) + "\n  </p>"


def bullets_html(lines: list[str]) -> str:
    return ('  <ul class="method">\n'
            + "\n".join("    <li>" + to_html(b[2:]) + "</li>" for b in lines) + "\n  </ul>")


def site_meta() -> str:
    d = (f"artpp::map — a header-only adaptive radix tree map for C++20 with std::map's "
         f"interface and O(key-length) operations. Measured {DATE}: point lookups "
         f"{f_range(ratios('m5', LIBART, 'hit'))} libart's speed on an Apple M5 Max and "
         f"{f_range(ratios('x86', LIBART, 'hit'))} on an x86-64 server (below 1 is slower); "
         f"{unodb_range('m5', 'hit')} and {unodb_range('x86', 'hit')} faster than unodb on "
         f"32-byte keys.")
    og = ("Header-only C++20. O(key length), no comparisons, no rebalancing. "
          "Benchmarked against libart, unodb, absl::btree_map and std::map on two machines.")
    return (f'<meta name="description" content="{html.escape(d, quote=True)}">\n'
            f'<meta property="og:description" content="{html.escape(og, quote=True)}">')


def site_stats() -> str:
    x = {w: f_range(ratios("x86", LIBART, "hit", (w,))) for w in WORKLOADS}

    def stat(n: str, label: str) -> str:
        return (f'    <div class="stat"><div class="n">{n}</div>'
                f'<div class="l">{to_html(label)}</div></div>')
    return "\n".join([
        '  <div class="stats">',
        stat(f_range(ratios("m5", LIBART, "hit")),
             "point lookups against libart on the Apple M5 Max: faster on all four workloads "
             "with both allocators"),
        stat(f_range(ratios("x86", LIBART, "hit")),
             f"point lookups against libart on the x86-64 server: {x['dict']} dictionary, "
             f"{x['clustered']} clustered, {x['sequential']} sequential, and {x['uniform']} "
             f"on uniform random integers, which is slower"),
        stat(f_range([B[m].ratio(UNODB, c, "hit") for m in MACHINES for c in (BUF_POOL, BUF_STD)]),
             f"faster lookups than unodb on 32-byte keys, both machines; inserts "
             f"{f_range([B[m].ratio(UNODB, c, 'insert') for m in MACHINES for c in (BUF_POOL, BUF_STD)])}, "
             f"`lower_bound` "
             f"{f_range([B[m].ratio(UNODB, c, 'lbound') for m in MACHINES for c in (BUF_POOL, BUF_STD)])}"),
        stat(f_range([r for m in MACHINES for r in ratios(m, BTREE, "hit")]),
             f"point lookups against `absl::btree_map` across both machines "
             f"(M5 {f_range(ratios('m5', BTREE, 'hit'))}, x86 {f_range(ratios('x86', BTREE, 'hit'))}; "
             f"below 1 is slower)"),
        "  </div>"])


def site_hit() -> str:
    pool_uniform = {m: f_x(M[m].ratio(STD, POOL, "uniform", "hit")) for m in MACHINES}
    text = f"""
        Left: Apple M5 Max. Right: the x86-64 server. The charts' `artpp::map` row is the
        bundled `line_pool` allocator, `artpp::map<buckets>` is `mode::buckets` on the same
        allocator, and the `std::allocator` row is the map with no setup. Bars are the median
        of {len(M['m5'].files)} runs. {libart_lookup_sentence()}. {compare_maps_sentence()}.
        On uniform random integers `line_pool` lookups are {pool_uniform['m5']} the
        `std::allocator` map's speed on the M5 and {pool_uniform['x86']} on the x86-64 server:
        `line_pool` is not slower on uniform keys on either machine. The cause of the difference
        between the two machines is not yet known; huge pages were tried on the x86-64
        server and did not help. The table gives every ratio; a range in parentheses is the
        spread over the runs where it exceeds 10 %."""
    return "\n".join([figs("hit"), para(text), html_table(*hit_table()),
                      para("Where artpp is slower on lookups (every cell below 1):"),
                      bullets_html([behind_bullet(b, "hit") for b in (LIBART, BTREE, STDMAP)])])


def site_op(o: str, lead: str) -> str:
    bases = (BTREE,) if o == "lbound" else (LIBART, BTREE)
    return "\n".join([figs(o), para(lead + " Where artpp is slower (ratios are artpp's speed "
                                    "relative to the baseline; the README has the full table):"),
                      bullets_html([behind_bullet(b, o) for b in bases])])


def site_lbound() -> str:
    v = {m: f_range(ratios(m, BTREE, "lbound")) for m in MACHINES}
    return site_op("lbound", f"""
        Positioning at the next-greater key is the query an ordered map adds over a hash
        map. libart has no such call (shown as unsupported). Against `absl::btree_map`,
        artpp's `lower_bound` is {v['m5']} its speed on the M5 and {v['x86']} on the x86-64
        server, depending on the workload: faster on clustered strings and sequential
        integers on both machines, slower on uniform random integers on both.""")


def site_insert() -> str:
    pool = {m: f_range([M[m].ratio(STD, POOL, w, "insert") for w in WORKLOADS]) for m in MACHINES}
    return site_op("insert", f"""
        Both allocators are on the charts. The same tree on `line_pool` builds
        {pool['m5']} as fast as on `std::allocator` on the M5 and {pool['x86']} on the x86-64
        server. Against libart the result depends on the keys: dictionary words build more
        slowly on both machines, sequential integers faster on both.""")


def site_scan() -> str:
    c_scan = f_range([M[m].ratio(BTREE, BUCKETS, "clustered", "scan") for m in MACHINES])
    d_scan = f_range([M[m].ratio(POOL, BUCKETS, "dict", "scan") for m in MACHINES])
    s_n, s_all = count_behind(BTREE, "scan")
    return site_op("scan", f"""
        Full in-order traversals (artpp through `for_each_value`). In the default mode artpp scans more
        slowly than `absl::btree_map` in {s_n} of {s_all} cells. `mode::buckets` stores key
        tails in packed pages: on dictionary words it scans {d_scan} as fast as the default
        mode, and on clustered strings {c_scan} as fast as `absl::btree_map`; on sequential
        integers it is slower than the default mode.""")


def site_lbound_checks() -> None:
    for m in MACHINES:
        for w in ("clustered", "sequential"):
            assert not any(slower(r) for r in ratios(m, BTREE, "lbound", (w,)))
        assert all(slower(r) for r in ratios(m, BTREE, "lbound", ("uniform",)))


def site_buffer() -> str:
    return "\n".join([
        para(f"""Random 32-byte keys, {B['m5'].n // 1_000_000}M of them, each container built and
        measured on its own; nanoseconds per operation (per element for scans), minimum over
        the runs ({runs_phrase('buffer')}). unodb ran on the identical keys as
        `unodb::db<unodb::key_view, std::uint64_t>`. art_map is absent: the benchmark source
        records that it does not compile for a key longer than 16 bytes."""),
        html_table(*buffer_table()),
        para("How many times faster artpp is (below 1 is slower):"),
        html_table(*buffer_ratio_table()),
        para(f"""Against unodb, {unodb_sentence()}. Against libart, lookups are
        {f_range([B['m5'].ratio('libart', c, 'hit') for c in (BUF_POOL, BUF_STD)])} its speed on the M5 and
        {f_range([B['x86'].ratio('libart', c, 'hit') for c in (BUF_POOL, BUF_STD)])} on the x86-64 server,
        where artpp is slower. Ordered scans are slower than libart's and
        `absl::btree_map`'s on both machines.""")])


def site_method() -> str:
    return para(f"""
        Methodology: measured {DATE} on the release code ({RELEASE_CODE}). M5:
        {MACHINE_LONG['m5']}; the machine was in use (load averages {load_average_note()}).
        x86: {MACHINE_LONG['x86']}; load average under 2.5. The main suite ran
        {len(M['m5'].files)} times per machine: times are medians, ratios are medians of the
        per-run ratios. The 32-byte-key numbers are the minimum over the runs.
        {workloads_sentence()} (typed APIs; libart receives the identical big-endian bytes).
        Data:
        [results-m5.csv](results-m5.csv), [results-x86.csv](results-x86.csv),
        [raw runs and the script that produced every number on this page]({REPO}/tree/main/docs/bench/{DATE})
        · engine: [bench/engine.hpp]({REPO}/blob/main/bench/engine.hpp). A
        [regression gate]({REPO}/blob/main/tools/perf_gate.py) compares the working tree with
        a baseline commit on this same benchmark (interleaved runs, paired ratios); it is run
        by hand on a quiet machine, not in CI.""")


def site_compare() -> str:
    return "\n".join([
        para(f"**libart.** {libart_lookup_sentence()}.", "sub"),
        para(f"**unodb.** Measured single-threaded, {unodb_sentence()}.", "sub"),
        para("**art_map.** Not measured: its keys are limited to 16 bytes, so it cannot run "
             "the string or 32-byte workloads. No speed claim is made against it.", "sub")])


# ── release-note blocks ─────────────────────────────────────────────────────────────────
def release_points() -> str:
    return three_points(f"{REPO}#compared-with-other-radix-trees", f"{REPO}#performance",
                        "on both machines")


def release_tables() -> str:
    head = ["times faster than unodb", "M5 `line_pool`", "M5 `std::allocator`",
            "x86 `line_pool`", "x86 `std::allocator`"]
    rows = [[BUF_HEAD[c]] + [f_x(B[m].ratio(UNODB, a, c)) for m in MACHINES for a in (BUF_POOL, BUF_STD)]
            for c in BUF_COLS]
    return f"""\
Point lookups (present keys). `ns` is artpp's median time over {len(M['m5'].files)} runs; the
ratio columns are how many times faster artpp is (below 1 is slower). M5 =
{MACHINE_LONG['m5']}; x86 = {MACHINE_LONG['x86']}.

{md_table(*hit_table(spread=False, stdmap=False))}

Random 32-byte keys, {B['m5'].n // 1_000_000}M of them, against unodb (minimum over the runs):

{md_table(head, rows)}

The README has the other operations (insert, miss, `lower_bound`, scan, erase),
the spread of the runs, bucket mode, the full 32-byte-key table and
`artpp::set`: {REPO}#performance"""


# ── output ──────────────────────────────────────────────────────────────────────────────
BLOCKS = {
    "README.md": {
        "intro": readme_intro, "method": method_text, "hit": readme_hit, "ops": readme_ops,
        "buckets": readme_buckets, "buffer": readme_buffer, "set": readme_set,
        "filebacked": readme_filebacked,
        "compare-libart": readme_compare_libart, "compare-unodb": readme_compare_unodb,
    },
    "docs/index.html": {
        "meta": site_meta, "stats": site_stats, "hit": site_hit, "lbound": site_lbound,
        "insert": site_insert, "scan": site_scan, "buffer": site_buffer, "method": site_method,
        "compare": site_compare, "filebacked": site_filebacked,
    },
    "docs/RELEASE-0.1.0.md": {"points": release_points, "tables": release_tables,
                              "filebacked": release_filebacked},
}


def results_csv(m: str) -> str:
    lines = ["contestant,workload,op,n,ns_per_op"]
    for key in M[m].order:
        lines.append(f"{key[0]},{key[1]},{key[2]},{M[m].n[key]},{M[m].ns(*key):.2f}")
    return "\n".join(lines) + "\n"


def splice(text: str, name: str, body: str, path: str) -> str:
    pat = re.compile(r"(<!-- generated:" + re.escape(name) + r" [^>]*-->\n).*?(<!-- /generated:"
                     + re.escape(name) + r" -->)", re.S)
    assert len(pat.findall(text)) == 1, f"{path}: block '{name}' must occur exactly once"
    return pat.sub(lambda mo: mo.group(1) + "\n" + body.rstrip("\n") + "\n\n" + mo.group(2), text)


def charts(check: bool) -> list[str]:
    stale = []
    for m, sub, label in (("m5", "charts", "Apple M5 Max"), ("x86", "charts/x86", "AMD EPYC-Turin, x86-64")):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) if check else DOCS / sub
            subprocess.run([sys.executable, str(DOCS / "gen_charts.py"), str(DOCS / f"results-{m}.csv"),
                            str(out), label], check=True, stdout=subprocess.DEVNULL)
            if check:
                for f in sorted(out.glob("*.svg")):
                    dst = DOCS / sub / f.name
                    if not dst.exists() or dst.read_text() != f.read_text():
                        stale.append(str(dst.relative_to(ROOT)))
    return stale


def links(path: str) -> list[str]:
    """Relative links and images of a document that do not exist."""
    p = ROOT / path
    text = p.read_text()
    if path.endswith(".html"):
        refs = re.findall(r'(?:href|src)="([^"]+)"', text)
    else:
        refs = re.findall(r'\[[^\]]+\]\(([^)\s]+)\)', text) + re.findall(r'(?:href|src)="([^"]+)"', text)
    bad = []
    anchors = None
    for r in refs:
        if re.match(r"[a-z]+:", r):
            continue
        target, _, frag = r.partition("#")
        if target:
            if not (p.parent / target).exists():
                bad.append(r)
        elif path.endswith(".md"):
            if anchors is None:
                anchors = set()
                for h in re.findall(r"^#+ (.+)$", text, re.M):
                    a = re.sub(r"[^\w\- ]", "", h.lower().replace("`", "")).strip().replace(" ", "-")
                    anchors.add(a)
            if frag not in anchors:
                bad.append(r)
        elif f'id="{frag}"' not in text:
            bad.append(r)
    return bad


def main() -> int:
    check = "--check" in sys.argv[1:]
    check_wording()
    site_lbound_checks()
    stale: list[str] = []

    def emit(rel: str, new: str) -> None:
        p = ROOT / rel
        if not p.exists() or p.read_text() != new:
            stale.append(rel)
            if not check:
                p.write_text(new)

    for m in MACHINES:
        emit(f"docs/results-{m}.csv", results_csv(m))
    for rel, blocks in BLOCKS.items():
        text = (ROOT / rel).read_text()
        named = set(re.findall(r"<!-- generated:(\S+) ", text))
        assert named == set(blocks), f"{rel}: blocks {sorted(named)} != {sorted(blocks)}"
        for name, fn in blocks.items():
            text = splice(text, name, fn(), rel)
        emit(rel, text)
    stale += charts(check)
    broken = {rel: links(rel) for rel in BLOCKS}
    broken = {k: v for k, v in broken.items() if v}

    if check:
        for s in stale:
            print(f"STALE   {s}")
        for rel, bad in broken.items():
            for b in bad:
                print(f"BROKEN  {rel}: {b}")
        if stale or broken:
            return 1
        print("ok: CSVs, charts and every generated block match the raw runs; all relative "
              "links and images exist")
        return 0

    for name in ("method", "hit", "ops", "buckets", "buffer", "set", "filebacked"):
        print(f"\n===== README: {name} =====\n")
        print(BLOCKS["README.md"][name]())
    print(f"\nupdated: {', '.join(stale) if stale else 'nothing (already current)'}")
    for rel, bad in broken.items():
        for b in bad:
            print(f"BROKEN LINK  {rel}: {b}")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
