#!/usr/bin/env python3
"""Performance gate: the working tree against a baseline commit, measured with ONE harness.

    tools/perf_gate.py                      # vs the June baseline and vs the merge-base with main
    tools/perf_gate.py --baseline <rev>     # vs any commit (repeatable)
    tools/perf_gate.py --bin base=<artpp_bench> --bin cand=<artpp_bench> [--bin ...]
                                            # compare binaries that are already built

What it does, per baseline:
  1. extracts the baseline's include/ directory (git archive; the work tree is not touched);
  2. builds bench/bench_main.cpp twice in one build directory: `artpp_bench` against the
     working tree's headers and `artpp_bench_base` against the baseline's. Same harness, same
     compiler, same flags: a difference between the two binaries is the library's;
  3. runs the two INTERLEAVED (base, cand, cand, base, ...), one process at a time;
  4. for every contestant x workload x op prints the median of the paired ratios cand/base
     and how many pairs the candidate won.

An artpp row FAILS when the median paired ratio is above 1 + tolerance (default 5 %) and the
candidate lost every pair but at most one. The other contestants (libart, absl::btree_map) are
the control: their code is identical in both binaries, so their ratios show what the machine
did during the run. If the median control ratio is off by more than the control tolerance
(default 3 %) the run is reported as inconclusive.

Exit status: 0 pass, 1 regression, 2 inconclusive (noisy machine), 3 could not build or run.

Run it on a quiet machine: it prints the load average before it starts timing, and nothing
else of yours should be running (no builds) while it does.
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys

JUNE = "f32e8d9"  # the June baseline: the reference the hot paths are held to
DEFAULT_CONTESTANTS = "artpp::map,artpp::map (std::allocator),libart,absl::btree_map"
OPS = ["insert", "hit", "miss", "lbound", "scan", "erase"]


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, **kw).stdout.strip()


def build_pair(root, work, rev, jobs):
    """Build artpp_bench (working tree) and artpp_bench_base (headers of `rev`)."""
    sha = sh(["git", "-C", root, "rev-parse", "--short=12", rev + "^{commit}"])
    inc = os.path.join(work, "base-" + sha)
    os.makedirs(inc, exist_ok=True)
    tar = subprocess.Popen(["git", "-C", root, "archive", sha, "include"], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", inc], stdin=tar.stdout, check=True)
    if tar.wait() != 0:
        raise RuntimeError("git archive failed for " + rev)
    bdir = os.path.join(work, "build-" + sha)
    log = os.path.join(work, "build-" + sha + ".log")
    with open(log, "w") as lf:
        gen = ["-G", "Ninja"] if subprocess.run(["which", "ninja"], stdout=subprocess.DEVNULL).returncode == 0 else []
        subprocess.run(["cmake", "-S", root, "-B", bdir, *gen, "-DCMAKE_BUILD_TYPE=Release",
                        "-DARTPP_BENCHMARKS=ON", "-DARTPP_TESTS=OFF",
                        "-DARTPP_BENCH_BASELINE_INCLUDE=" + os.path.join(inc, "include")],
                       check=True, stdout=lf, stderr=subprocess.STDOUT)
        subprocess.run(["cmake", "--build", bdir, "-j", str(jobs), "--target", "artpp_bench", "artpp_bench_base"],
                       check=True, stdout=lf, stderr=subprocess.STDOUT)
    return sha, os.path.join(bdir, "bin", "artpp_bench_base"), os.path.join(bdir, "bin", "artpp_bench")


def run_once(binary, n, reps, contestants, out_csv):
    subprocess.run([binary, str(n), str(reps), out_csv, contestants], check=True,
                   stdout=subprocess.DEVNULL)
    rows = {}
    with open(out_csv, newline="") as f:
        for r in csv.DictReader(f):
            rows[(r["contestant"], r["workload"], r["op"])] = float(r["ns_per_op"])
    return rows


def measure(bins, pairs, n, reps, contestants, work):
    """bins: [(label, path)], the first is the base. Returns {label: [rows per round]}."""
    res = {label: [] for label, _ in bins}
    for i in range(pairs):
        order = bins if i % 2 == 0 else list(reversed(bins))  # base,cand / cand,base / ...
        for label, path in order:
            res[label].append(run_once(path, n, reps, contestants, os.path.join(work, "run-%s-%d.csv" % (label, i))))
        print("  round %d/%d done   load %.2f" % (i + 1, pairs, os.getloadavg()[0]), flush=True)
    return res


def report(res, bins, tol, ctol):
    base = bins[0][0]
    keys = list(res[base][0].keys())
    pairs = len(res[base])
    need_lost = pairs if pairs < 3 else pairs - 1
    failed, status = [], 0
    for label, _ in bins[1:]:
        print("\n%s vs %s: ns/op medians, median paired ratio %s/%s, pairs won by %s (of %d)" %
              (label, base, label, base, label, pairs))
        print("%-28s %-11s %-7s %9s %9s %7s %5s" % ("contestant", "workload", "op", base, label, "ratio", "won"))
        controls = []
        for k in keys:
            b = [r[k] for r in res[base]]
            c = [r[k] for r in res[label] if k in r]
            if len(c) != len(b):
                continue
            ratios = [y / x for x, y in zip(b, c)]
            med, won = statistics.median(ratios), sum(1 for x, y in zip(b, c) if y < x)
            is_artpp = k[0].startswith("artpp::")
            mark = ""
            if is_artpp:
                if med > 1 + tol and (pairs - won) >= need_lost:
                    mark = "  FAIL"
                    failed.append((label, k, med, won))
                elif med < 1 - tol and won >= need_lost:
                    mark = "  faster"
            else:
                controls.append(med)
                if abs(med - 1) > tol:
                    mark = "  (control moved)"
            print("%-28s %-11s %-7s %9.1f %9.1f %7.3f %2d/%d%s" %
                  (k[0], k[1], k[2], statistics.median(b), statistics.median(c), med, won, pairs, mark))
        if controls:
            cm = statistics.median(controls)
            worst = max(controls, key=lambda x: abs(x - 1))
            print("control rows (identical code in both binaries): median ratio %.3f, worst %.3f" % (cm, worst))
            if abs(cm - 1) > ctol:
                print("INCONCLUSIVE: the control moved by more than %.0f %%; rerun on a quiet machine" % (ctol * 100))
                status = max(status, 2)
    if failed:
        print("\nREGRESSIONS (median paired ratio above %.2f and at most one pair won):" % (1 + tol))
        for label, k, med, won in failed:
            print("  %-6s %-28s %-11s %-7s x%.3f, won %d/%d" % (label, k[0], k[1], k[2], med, won, pairs))
        return 1
    if status == 0:
        print("\nPASS: no artpp row is slower than its baseline beyond %.0f %%" % (tol * 100))
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", action="append", metavar="REV",
                    help="baseline commit (repeatable). Default: %s (June) and the merge-base with main" % JUNE)
    ap.add_argument("--bin", action="append", metavar="LABEL=PATH",
                    help="compare existing artpp_bench binaries instead of building; the first is the base")
    ap.add_argument("--pairs", type=int, default=5, help="interleaved rounds (default 5)")
    ap.add_argument("--n", type=int, default=1000000, help="keys per workload (default 1000000)")
    ap.add_argument("--reps", type=int, default=5, help="repetitions of the read ops inside one run (default 5)")
    ap.add_argument("--tolerance", type=float, default=0.05, help="allowed slowdown of an artpp row (default 0.05)")
    ap.add_argument("--control-tolerance", type=float, default=0.03, help="allowed drift of the control (default 0.03)")
    ap.add_argument("--contestants", default=DEFAULT_CONTESTANTS, help="comma-separated contestant names")
    ap.add_argument("--work", default=None, help="scratch directory (default <repo>/build/perf-gate)")
    ap.add_argument("--jobs", type=int, default=4, help="build parallelism (default 4)")
    a = ap.parse_args()

    root = sh(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "--show-toplevel"])
    work = a.work or os.path.join(root, "build", "perf-gate")
    os.makedirs(work, exist_ok=True)

    jobs = []  # [(title, [(label, path)])]
    try:
        if a.bin:
            bins = [tuple(x.split("=", 1)) for x in a.bin]
            jobs.append(("binaries: " + ", ".join(l for l, _ in bins), bins))
        else:
            revs = a.baseline
            if not revs:
                revs = [JUNE]
                for main_ref in ("origin/main", "main"):
                    p = subprocess.run(["git", "-C", root, "merge-base", "HEAD", main_ref], text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                    if p.returncode == 0:
                        revs.append(p.stdout.strip())
                        break
            seen = set()
            for rev in revs:
                sha = sh(["git", "-C", root, "rev-parse", "--short=12", rev + "^{commit}"])
                if sha in seen:
                    continue
                seen.add(sha)
                print("building working tree and baseline %s (%s) ..." % (rev, sha), flush=True)
                sha, base_bin, cand_bin = build_pair(root, work, rev, a.jobs)
                jobs.append(("working tree vs %s" % sha, [("base", base_bin), ("tree", cand_bin)]))
    except (subprocess.CalledProcessError, RuntimeError) as e:
        print("perf_gate: build failed: %s (logs in %s)" % (e, work), file=sys.stderr)
        return 3

    status = 0
    for title, bins in jobs:
        print("\n== %s ==" % title)
        print("load average before timing: %.2f %.2f %.2f" % os.getloadavg(), flush=True)
        try:
            res = measure(bins, a.pairs, a.n, a.reps, a.contestants, work)
        except subprocess.CalledProcessError as e:
            print("perf_gate: a benchmark run failed: %s" % e, file=sys.stderr)
            return 3
        status = max(status, report(res, bins, a.tolerance, a.control_tolerance)) if status != 1 else \
            (report(res, bins, a.tolerance, a.control_tolerance) or 1)
    return status


if __name__ == "__main__":
    sys.exit(main())
