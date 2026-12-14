"""Summarise a benchmark_all.py results folder, with the student-cohort columns.

    .venv311\Scripts\python.exe scripts\study_plans\summarize_benchmark.py results\benchmark_cohorts_2026-12-14

Per algorithm: runs, mean and s.d. fitness, mean hard (and how much of it is cohorts), runs where every
plan cohort can register, mean unscheduled, mean report-only pairwise problems, median seconds; then
the cohorts that fail most often across all runs.
"""
import collections
import json
import pathlib
import statistics as st
import sys


def main():
    folder = pathlib.Path(sys.argv[1])
    rows = collections.defaultdict(list)
    for f in sorted(folder.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["algorithm"]].append(r)
    head = (f"{'algorithm':12s} {'runs':>4s} {'fitness':>8s} {'sd':>7s} {'hard':>6s} {'cohort':>7s} "
            f"{'0-cohort runs':>13s} {'unsched':>7s} {'pairwise':>8s} {'soft':>7s} {'sec':>6s}")
    print(head)
    order = sorted(rows, key=lambda a: -st.mean(r["fitness"] for r in rows[a]))
    fails = collections.Counter()
    for a in order:
        rs = rows[a]
        mean = lambda k: st.mean(r[k] for r in rs)  # noqa: E731
        coh = [r["hard_parts"].get("student_cohorts", 0) for r in rs]
        sd = st.stdev(r["fitness"] for r in rs) if len(rs) > 1 else 0.0
        print(f"{a:12s} {len(rs):4d} {mean('fitness'):8.4f} {sd:7.4f} {mean('hard'):6.1f} {st.mean(coh):7.2f} "
              f"{sum(c == 0 for c in coh):6d}/{len(rs):<6d} {mean('unscheduled'):7.1f} "
              f"{mean('cohort_pairwise_problems'):8.1f} {mean('soft_penalty'):7.0f} "
              f"{st.median(r['seconds'] for r in rs):6.0f}")
        if a != "manual":
            for r in rs:
                fails.update(r.get("cohort_failed", []))
    print("\nmost frequent failing cohorts (all algorithms, all runs):")
    for name, n in fails.most_common(12):
        print(f"  {n:4d}  {name}")


if __name__ == "__main__":
    main()
