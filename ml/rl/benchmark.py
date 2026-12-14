"""Benchmark RL policies on the real snapshot: one JSON line per (model, seed).

    python ml/rl/benchmark.py --models static,static:noxgb,return_xgb,fqi_xgb --seeds 1-30
    python ml/rl/benchmark.py --models fqi_xgb --seeds 1-5 --local-search
    python ml/rl/benchmark.py --models greedy --seeds 1      # reference

A model name is a file under ml/models/rl/ ("fqi_xgb" -> fqi_xgb.json),
"static[:mode]" for the static ranker alone, "greedy" for greedy.py, or
"ml_greedy[:source]" for ml_greedy.py with a SCORE_SOURCES table.
Fitness is always calculate_fitness on the FINALIZED schedule.
"""
import argparse
import json
import multiprocessing as mp
import time

from common import load_data, parse_seeds

from backend.Optimization.Algorithims import rl_scheduler as RL  # noqa: E402
from backend.Optimization.evaluation import (  # noqa: E402
    build_timeslot_guideline_cache, calculate_fitness, count_hard_conflicts,
    count_scheduled_sections, count_timeslot_guideline_conflicts, soft_violation_counts,
    total_soft_penalty, total_time_penalty,
)

_STATE = {}


def _measure(schedule, seconds):
    s, rooms, ts, cache = (_STATE[k] for k in ("sections", "rooms", "timeslots", "cache"))
    soft = soft_violation_counts(schedule, rooms, ts)
    return {
        "seconds": round(seconds, 1),
        "fitness": calculate_fitness(schedule, rooms, sections=s, timeslots=ts,
                                     valid_timeslot_cache=cache),
        "hard": count_hard_conflicts(schedule, rooms),
        "unscheduled": len(s) - count_scheduled_sections(schedule, s),
        "soft_violations": sum(soft.values()),
        "department": soft["department"],
        "soft_penalty": round(
            total_soft_penalty(schedule, rooms)
            + count_timeslot_guideline_conflicts(schedule, s, ts, valid_timeslot_cache=cache)
            + total_time_penalty(schedule, ts), 2),
        "soft": soft,
    }


def _run(job):
    model, seed, local_search = job
    if not _STATE:
        sections, rooms, timeslots = load_data()
        _STATE.update(sections=sections, rooms=rooms, timeslots=timeslots,
                      cache=build_timeslot_guideline_cache(sections, timeslots), envs={})
    s, rooms, ts, cache = (_STATE[k] for k in ("sections", "rooms", "timeslots", "cache"))

    if model.startswith("ml_greedy"):
        from backend.Optimization.Algorithims.ml_greedy import ml_greedy_schedule
        source = model.partition(":")[2] or "hybrid"
        t0 = time.time()
        schedule = ml_greedy_schedule(s, ts, rooms, seed=seed, score_source=source,
                                      valid_timeslot_cache=cache)
        return {"model": f"ml_greedy:{source}", "seed": seed,
                **_measure(schedule, time.time() - t0)}

    if model == "greedy":
        from backend.Optimization.Algorithims.greedy import greedy_schedule
        t0 = time.time()
        schedule = greedy_schedule(s, ts, rooms)
        return {"model": model, "seed": seed, **_measure(schedule, time.time() - t0)}

    name, _, mode = model.partition(":")
    policies = _STATE.setdefault("policies", {})
    if model not in policies:
        policies[model] = RL.load_policy(name, mode or None)
    loaded = policies[model]
    key = (loaded.mode, loaded.top_k)
    if key not in _STATE["envs"]:
        _STATE["envs"][key] = RL.SchedulingEnv(s, ts, rooms, mode=loaded.mode,
                                               top_k=loaded.top_k, valid_timeslot_cache=cache)
    t0 = time.time()
    schedule, _ = RL.rl_schedule(s, ts, rooms, seed=seed, local_search=local_search,
                                 valid_timeslot_cache=cache, env=_STATE["envs"][key],
                                 policy=loaded.choose)
    return {"model": model + (" + LS" if local_search else ""), "seed": seed,
            "policy": loaded.description, **_measure(schedule, time.time() - t0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default="static,fqi_xgb")
    parser.add_argument("--seeds", default="1-5")
    parser.add_argument("--local-search", action="store_true")
    # Each worker imports xgboost (and with it sklearn/scipy); 18 of them ran a
    # 16 GB machine out of memory.
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    jobs = [(model, seed, args.local_search)
            for model in args.models.split(",") for seed in parse_seeds(args.seeds)]
    with mp.Pool(args.workers) as pool:
        for row in pool.imap_unordered(_run, jobs):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
