"""Loaders and statistics for the 0.1.0 benchmark runs kept beside this file.

Raw files (one directory per machine, `m5/` and `x86/`):
  main-N.csv     artpp_bench: contestant,workload,op,n,ns_per_op          (7 runs)
  buffer-N.txt   artpp_bench_buffer: 32-byte keys, N=10M                   (3 runs M5, 2 x86)
  unodb-N.txt    bench_buffer_unodb: unodb on the same 32-byte workload    (same)
  ordered-N.txt  artpp_ordered_bench: artpp::set / absl::btree_set / std::set, 2M keys
  filebacked-N.csv/.txt  artpp_bench_filebacked: contestant,workload,metric,n,value (3 runs)
  log-filebacked.txt     the load averages before each of those runs

Statistics, as published:
  main suite     absolute ns/op = median over the runs of a cell;
                 "times faster" = median over the runs of the per-run ratio
                 baseline_ns / artpp_ns (both taken from the same run);
                 a spread (min-max over the runs) is given where it exceeds 10 %
                 of the median.
  buffer, unodb, ordered: the minimum over the runs of each figure (one M5 buffer
                 run started under a load average of 44, see m5/log.txt).
  file-backed    like the main suite: median over the runs, ratios as the median of the
                 per-run ratios; the one-shot figures (checkpoint, sync, reopen) are
                 medians with the range over the runs.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent

MACHINES = ("m5", "x86")
MACHINE_NAME = {"m5": "Apple M5 Max", "x86": "AMD EPYC-Turin"}
MACHINE_LONG = {
    "m5": "Apple M5 Max, macOS 26.3, Apple clang 17, `-O3`",
    "x86": "AMD EPYC-Turin virtual machine (16 vCPUs), x86-64 Linux, clang++ 20, "
           "libstdc++ 15, `-O3`, pinned to one core",
}

POOL = "artpp::map"
BUCKETS = "artpp::map<buckets>"
STD = "artpp::map (std::allocator)"
LIBART = "libart"
BTREE = "absl::btree_map"
STDMAP = "std::map"

WORKLOADS = ("dict", "clustered", "uniform", "sequential")
WORKLOAD_NAME = {
    "dict": "dictionary words",
    "clustered": "clustered strings",
    "uniform": "uniform `u64`",
    "sequential": "sequential `u64`",
}
OPS = ("insert", "hit", "miss", "lbound", "scan", "erase")
OP_NAME = {"insert": "insert", "hit": "hit", "miss": "miss", "lbound": "`lower_bound`",
           "scan": "scan", "erase": "erase"}
SPREAD_LIMIT = 0.10


class Main:
    """The main suite of one machine: every run of every cell."""

    def __init__(self, machine: str) -> None:
        self.machine = machine
        self.files = sorted((HERE / machine).glob("main-*.csv"),
                            key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
        self.runs: list[dict[tuple[str, str, str], float]] = []
        self.order: list[tuple[str, str, str]] = []
        self.n: dict[tuple[str, str, str], int] = {}
        for i, f in enumerate(self.files):
            run: dict[tuple[str, str, str], float] = {}
            with f.open() as fh:
                for r in csv.DictReader(fh):
                    key = (r["contestant"], r["workload"], r["op"])
                    run[key] = float(r["ns_per_op"])
                    if i == 0:
                        self.order.append(key)
                        self.n[key] = int(r["n"])
            self.runs.append(run)
        for run in self.runs:
            assert set(run) == set(self.order), f"{machine}: runs differ in their cells"

    def has(self, c: str, w: str, o: str) -> bool:
        return (c, w, o) in self.n

    def values(self, c: str, w: str, o: str) -> list[float]:
        return [run[(c, w, o)] for run in self.runs]

    def ns(self, c: str, w: str, o: str) -> float:
        return median(self.values(c, w, o))

    def ns_spread(self, c: str, w: str, o: str) -> tuple[float, float] | None:
        v = self.values(c, w, o)
        return (min(v), max(v)) if (max(v) - min(v)) / median(v) > SPREAD_LIMIT else None

    def ratios(self, base: str, c: str, w: str, o: str) -> list[float]:
        """Per run: how many times faster `c` is than `base` (base_ns / c_ns)."""
        return [run[(base, w, o)] / run[(c, w, o)] for run in self.runs]

    def ratio(self, base: str, c: str, w: str, o: str) -> float:
        return median(self.ratios(base, c, w, o))

    def ratio_spread(self, base: str, c: str, w: str, o: str) -> tuple[float, float] | None:
        v = self.ratios(base, c, w, o)
        return (min(v), max(v)) if (max(v) - min(v)) / median(v) > SPREAD_LIMIT else None


BUF_COLS = ("insert", "hit", "scan", "lbound")
BUF_ROWS = (  # label in the raw file -> name used in the tables
    ("artpp::map (line_pool)", "artpp::map (line_pool)"),
    ("artpp::map (std::alloc)", "artpp::map (std::allocator)"),
    ("libart", "libart"),
    ("absl::btree_map", "absl::btree_map"),
    ("std::map", "std::map"),
    ("std::unordered_map", "std::unordered_map"),
)
BUF_POOL, BUF_STD, UNODB = "artpp::map (line_pool)", "artpp::map (std::allocator)", "unodb"


class Buffer:
    """32-byte keys, N=10M: the minimum over the runs of each figure; unodb merged in."""

    def __init__(self, machine: str) -> None:
        self.files = sorted((HERE / machine).glob("buffer-*.txt"))
        self.unodb_files = sorted((HERE / machine).glob("unodb-*.txt"))
        self.n: int | None = None
        per: dict[str, dict[str, list[float]]] = {}
        for f in self.files:
            text = f.read_text()
            n = int(re.search(r"N=(\d+)", text).group(1))
            assert self.n in (None, n)
            self.n = n
            for raw, name in BUF_ROWS:
                m = re.search(r"^\s*" + re.escape(raw) + r"\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$",
                              text, re.M)
                assert m, f"{f}: no row for {raw}"
                for col, tok in zip(BUF_COLS, m.groups()):
                    if tok != "n/a":
                        per.setdefault(name, {}).setdefault(col, []).append(float(tok))
            assert "art_map" in text and "does not compile" in text
        for f in self.unodb_files:
            m = re.search(r"unodb\s+N=(\d+)\s+insert=(\S+)\s+hit=(\S+)\s+ord-scan=(\S+)\s+"
                          r"lower_bound=(\S+)", f.read_text())
            assert m and int(m.group(1)) == self.n, f"{f}: unodb N differs"
            for col, tok in zip(BUF_COLS, m.groups()[1:]):
                per.setdefault(UNODB, {}).setdefault(col, []).append(float(tok))
        self.all = per
        self.min = {name: {col: min(v) for col, v in cols.items()} for name, cols in per.items()}

    def ns(self, name: str, col: str) -> float | None:
        return self.min[name].get(col)

    def ratio(self, base: str, name: str, col: str) -> float:
        """How many times faster `name` is than `base` (minimum against minimum)."""
        return self.min[base][col] / self.min[name][col]


SET_WORKLOADS = ("random 16B", "random alnum 16B", "short 3-7B")
SET_NAME = {"random 16B": "random 16 B", "random alnum 16B": "alphanumeric 16 B",
            "short 3-7B": "short 3–7 B"}
SETS = ("artpp::set", "absl::btree_set", "std::set")


class Ordered:
    """artpp::set vs absl::btree_set vs std::set: the minimum over the runs of find and insert."""

    def __init__(self, machine: str) -> None:
        self.files = sorted((HERE / machine).glob("ordered-*.txt"))
        self.find: dict[tuple[str, str], float] = {}
        self.insert: dict[tuple[str, str], float] = {}
        self.bytes: dict[tuple[str, str], float] = {}
        self.n: dict[str, int] = {}
        for f in self.files:
            w = None
            for line in f.read_text().splitlines():
                h = re.match(r"== (.+) \(N=(\d+)\) ==", line)
                if h:
                    w = h.group(1)
                    assert w in SET_WORKLOADS, w
                    self.n[w] = int(h.group(2))
                    continue
                m = re.match(r"\s+(\S+)\s+find\s+(\S+) ns\s+insert\s+(\S+) ns\s+(\S+) B/key", line)
                if m:
                    key = (w, m.group(1))
                    self.find[key] = min(self.find.get(key, 1e30), float(m.group(2)))
                    self.insert[key] = min(self.insert.get(key, 1e30), float(m.group(3)))
                    b = float(m.group(4))
                    assert self.bytes.get(key, b) == b, f"{f}: bytes/key differs between runs"
                    self.bytes[key] = b
        assert len(self.find) == len(SET_WORKLOADS) * len(SETS)


def load_average_note() -> str:
    """The load averages recorded during the M5 runs (m5/log.txt)."""
    main, buf = [], []
    for line in (HERE / "m5" / "log.txt").read_text().splitlines():
        m = re.match(r"\S+ (main|buffer) \d+ load (\S+)", line)
        if m:
            (main if m.group(1) == "main" else buf).append(float(m.group(2)))
    return (f"{min(main):.1f}–{max(main):.1f} during the main suite; the three 32-byte-key "
            f"runs started at {', '.join(f'{b:.1f}' for b in buf)}")


FB_ARTPP = "artpp::map (file)"
FB_BMI = "boost::multi_index (file)"
FB_BIPMAP = "boost::interprocess::map (file)"
FB_MEMORY = "artpp::map (memory)"
FB_OPS = ("insert", "hit", "miss", "lbound", "scan", "erase", "rehit_first", "rehit")


class FileBacked:
    """artpp_bench_filebacked: every run of every (contestant, workload, metric)."""

    def __init__(self, machine: str) -> None:
        self.files = sorted((HERE / machine).glob("filebacked-*.csv"))
        self.runs: list[dict[tuple[str, str, str], float]] = []
        self.n: dict[str, int] = {}
        for f in self.files:
            run = {}
            with f.open() as fh:
                for r in csv.DictReader(fh):
                    run[(r["contestant"], r["workload"], r["metric"])] = float(r["value"])
                    if r["metric"] == "hit":
                        self.n[r["workload"]] = int(r["n"])
            self.runs.append(run)
        for run in self.runs:
            assert set(run) == set(self.runs[0]), f"{machine}: file-backed runs differ in their cells"
            for (c, w, metric), v in run.items():  # every key read back after the reopen
                assert metric != "verify_bad" or v == 0, f"{machine}: {c}/{w} failed verification"
        text = (HERE / machine / "filebacked-1.txt").read_text()
        self.boost = re.search(r"^boost (\S+)", text, re.M).group(1)
        self.sso = int(re.search(r"internal buffer \((\d+)\)", text).group(1))
        self.long_keys = {w: int(re.search(rf"^{w}: \d+ \w+, (\d+) longer", text, re.M).group(1))
                          for w in ("dict", "clustered")}
        self.loads = [float(m.group(1)) for m in re.finditer(
            r"filebacked \d+ load\s+(\S+)", (HERE / machine / "log-filebacked.txt").read_text())]

    def values(self, c: str, w: str, metric: str) -> list[float]:
        return [run[(c, w, metric)] for run in self.runs]

    def med(self, c: str, w: str, metric: str) -> float:
        return median(self.values(c, w, metric))

    def span(self, c: str, w: str, metric: str) -> tuple[float, float]:
        v = self.values(c, w, metric)
        return min(v), max(v)

    def const(self, c: str, w: str, metric: str) -> float:
        v = self.values(c, w, metric)
        assert min(v) == max(v), f"{c}/{w}/{metric} differs between runs: {v}"
        return v[0]

    def ratio(self, base: str, c: str, w: str, metric: str) -> float:
        """Median over the runs of base / c: how many times faster (or smaller) `c` is."""
        return median(run[(base, w, metric)] / run[(c, w, metric)] for run in self.runs)

    def to_disk(self, c: str, w: str) -> list[float]:
        """Per run, microseconds until the data was written synchronously: light step + sync."""
        return [run[(c, w, "checkpoint")] + run[(c, w, "sync")] for run in self.runs]
