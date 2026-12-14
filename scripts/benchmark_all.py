
import argparse
import json
import multiprocessing as mp
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "results" / "benchmark"
_OPTIONS = {"registrar": False}
ALL = ["greedy", "genetic", "hybrid", "grasp", "pso", "ml_greedy", "rl", "alns", "simulated_annealing"]

_STATE = {}


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            seeds.extend(range(int(lo), int(hi) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def _load():
    if _STATE:
        return
    from build_ranking_dataset import load_data
    from backend.Optimization.evaluation import build_timeslot_guideline_cache
    sections, rooms, timeslots, manual = load_data()
    if _OPTIONS["registrar"]:
        # What the API does once registrar_practice is filled: the practice learned from this same base
        # schedule (constraints/registrar.py), active before any list or cache is built.
        from backend.Optimization.constraints import (
            RegistrarPractice, activate_registrar_practice, learn_registrar_practice)
        activate_registrar_practice(None)
        practice = learn_registrar_practice(sections, timeslots, rooms, [t for _, t in manual],
                                            [r for r, _ in manual])
        activate_registrar_practice(RegistrarPractice(practice))
    if _OPTIONS.get("cohorts"):
        # Student cohorts (constraints/cohorts.py), as the API loads them from student_cohorts: active
        # before any algorithm runs, so finalize_schedule repairs them and the hard tier counts them.
        from backend.Optimization.constraints import CohortSet, activate_cohorts
        activate_cohorts(CohortSet(json.loads(pathlib.Path(_OPTIONS["cohorts"]).read_text(encoding="utf-8"))))
    _STATE.update(sections=sections, rooms=rooms, timeslots=timeslots, manual=manual,
                  cache=build_timeslot_guideline_cache(sections, timeslots))


def measure(schedule, seconds, name, seed):
    from backend.Optimization.evaluation import (
        calculate_fitness, count_hard_conflicts, count_scheduled_sections,
        count_timeslot_guideline_conflicts, soft_violation_counts, total_soft_penalty,
        total_time_penalty, count_instructor_conflicts, count_room_conflicts,
        count_sibling_conflicts, count_room_rule_violations,
    )
    s, rooms, ts, cache = (_STATE[k] for k in ("sections", "rooms", "timeslots", "cache"))
    soft = soft_violation_counts(schedule, rooms, ts)
    room_pen = total_soft_penalty(schedule, rooms)
    time_pen = total_time_penalty(schedule, ts)
    guide_pen = count_timeslot_guideline_conflicts(schedule, s, ts, valid_timeslot_cache=cache)
    from backend.Optimization.constraints import cohort_report
    roomed = sum(1 for i in schedule if i.room_id is not None)
    timed = sum(1 for i in schedule if i.timeslot_id is not None)
    cohorts = cohort_report(schedule)
    return {
        "algorithm": name, "seed": seed, "seconds": round(seconds, 1),
        "fitness": calculate_fitness(schedule, rooms, sections=s, timeslots=ts,
                                     valid_timeslot_cache=cache),
        "hard": count_hard_conflicts(schedule, rooms),
        # The same total split by rule. hard_without_room_rules is what HANDOVER section 9 and
        # weight_sensitivity.json called "hard" (they predate the hard room rules).
        "hard_parts": {
            "instructor": count_instructor_conflicts(schedule),
            "room": count_room_conflicts(schedule),
            "sibling": count_sibling_conflicts(schedule),
            "room_rule": count_room_rule_violations(schedule, rooms),
            "student_cohorts": len(cohorts.get("hard_failed", [])),
        },
        # Report-only cohorts (year-digit programmes): cohort-streams with a never-compatible course pair.
        "cohort_pairwise_problems": len(cohorts.get("pairwise_failed", [])),
        "cohort_failed": [f"{c['cohort']} ({c['stream']})" for c in cohorts.get("hard_failed", [])],
        "hard_without_room_rules": count_hard_conflicts(schedule),
        "unscheduled": len(s) - count_scheduled_sections(schedule, s),
        "soft_violations": sum(soft.values()),
        "soft_penalty": round(room_pen + guide_pen + time_pen, 2),
        "room_penalty": round(room_pen, 3), "time_penalty": round(time_pen, 3),
        "guideline_penalty": round(guide_pen, 3),
        "roomed": roomed, "timed": timed,
        "room_per_roomed": round(room_pen / max(1, roomed), 4),
        "time_per_timed": round(time_pen / max(1, timed), 4),
        "soft": soft,
    }


def run_job(job):
    name, seed, options = job
    _OPTIONS.update(options)
    _load()
    from backend.Optimization.benchmark_seeds import seed_all
    s, rooms, ts = _STATE["sections"], _STATE["rooms"], _STATE["timeslots"]
    t0 = time.perf_counter()
    if name == "manual":
        # from_section, as the algorithms build their items: weight_sensitivity._item dropped campus and
        # enrolment, which mis-scored the manual's campus and capacity.
        from backend.models.models import ScheduleItem
        real = {t.id for t in ts}
        schedule = [ScheduleItem.from_section(sec, room_id=room, timeslot_id=t if t in real else None)
                    for sec, (room, t) in zip(s, _STATE["manual"])]
    elif name == "greedy":
        from backend.Optimization.engine import ALGORITHM_REGISTRY
        schedule = ALGORITHM_REGISTRY["greedy"](s, ts, rooms)
    else:
        from backend.Optimization.engine import ALGORITHM_REGISTRY
        seed_all(seed)
        schedule = ALGORITHM_REGISTRY[name](s, ts, rooms, num_runs=1, seeds=[seed])
    row = measure(schedule, time.perf_counter() - t0, name, seed)
    with open(pathlib.Path(_OPTIONS.get("out", OUT)) / f"{name}.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    print(f"{name} seed {seed}: {row['seconds']}s fitness={row['fitness']:.5f} "
          f"hard={row['hard']} (cohorts {row['hard_parts']['student_cohorts']}) "
          f"unsched={row['unscheduled']} penalty={row['soft_penalty']}", flush=True)
    return row


def done(name):
    path = OUT / f"{name}.jsonl"
    if not path.exists():
        return set()
    return {json.loads(line)["seed"] for line in path.read_text(encoding="utf-8").splitlines() if line}


def main():
    ap = argparse.ArgumentParser(description="Run registered algorithms on the snapshot, one JSON line per seed.")
    ap.add_argument("--algos", default=",".join(ALL))
    ap.add_argument("--seeds", default="1-30")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--manual", action="store_true")
    ap.add_argument("--registrar", action="store_true",
                    help="learn and load the registrar practice from this snapshot first")
    ap.add_argument("--cohorts", default=None,
                    help="cohort set JSON (scripts/study_plans/export_cohorts.py) to activate in every run")
    ap.add_argument("--out-dir", default=None,
                    help="results folder, relative to the repo root or absolute (default results/benchmark)")
    args = ap.parse_args()
    global OUT
    if args.out_dir:
        OUT = ROOT / args.out_dir     # an absolute path replaces ROOT
    OUT.mkdir(parents=True, exist_ok=True)
    options = {"registrar": args.registrar, "out": str(OUT),
               "cohorts": str(pathlib.Path(args.cohorts).resolve()) if args.cohorts else None}

    jobs = []
    if args.manual:
        jobs.append(("manual", 0, options))
    for name in ([] if args.manual else args.algos.split(",")):
        seeds = [1] if name == "greedy" else parse_seeds(args.seeds)
        jobs += [(name, sd, options) for sd in seeds if sd not in done(name)]
    print(f"{len(jobs)} jobs, {args.workers} workers", flush=True)
    # maxtasksperchild keeps a leaked cache in one run from piling up across a long benchmark.
    with mp.Pool(args.workers, maxtasksperchild=8) as pool:
        for _ in pool.imap_unordered(run_job, jobs):
            pass


if __name__ == "__main__":
    main()
