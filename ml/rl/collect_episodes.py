"""Log episodes of the behaviour policy for fitted Q iteration.

Behaviour: the static ranker (V3's score in mode xgb, the formula in mode
noxgb) with epsilon-random exploration inside its TOP_K; or, with
--behaviour-model, a trained Q model's choice with the same exploration around
it (a later round of ml/rl/iterate.py). One .npz per episode:

  ml/data/rl/<mode>/seed_<seed>.npz
    X          (N, K, F) float32  features of every candidate, per decision
    mask       (N, K)    bool     which candidate rows are real
    a          (N,)      int16    chosen row (-1: no allowed action)
    r          (N,)      float32  reward of the decision
    baseline   (N,)      float32  the section's contention-free minimum cost
    step       (N,)      int32    decision index
    cand_room, cand_ts (N, K)     candidate ids, for replay
    fitness, hard, unscheduled    the finalized schedule, computed live
    behaviour  str                "static" or the behaviour model's name

The decision order is fixed, so the next state of decision t is decision t+1
and nothing else needs storing.

    python ml/rl/collect_episodes.py --mode xgb --seeds 1001-1100 --workers 18
    python ml/rl/collect_episodes.py --mode xgb --seeds 1301-1400 --data-tag _it1         --behaviour-model rl_q --workers 8
    python ml/rl/collect_episodes.py --mode xgb --check 1001   # replay check
"""
import argparse
import json
import multiprocessing as mp
import time

import numpy as np

from common import DATA_DIR, load_data, parse_seeds
from q_tools import epsilon_q_policy, load_q_model

from backend.Optimization.Algorithims import rl_scheduler as RL  # noqa: E402
from backend.Optimization.constraints import finalize_schedule  # noqa: E402
from backend.Optimization.evaluation import (  # noqa: E402
    calculate_fitness, count_hard_conflicts, count_scheduled_sections,
)

_STATE = {}


def _init(mode, top_k=RL.TOP_K, behaviour_model=None):
    sections, rooms, timeslots = load_data()
    _STATE.update(sections=sections, rooms=rooms, timeslots=timeslots,
                  env=RL.SchedulingEnv(sections, timeslots, rooms, mode=mode, top_k=top_k),
                  q=load_q_model(behaviour_model)[0] if behaviour_model else None,
                  behaviour=behaviour_model or "static")


def _behaviour_policy(epsilon):
    if _STATE["q"] is None:
        return RL.epsilon_policy(epsilon)
    return epsilon_q_policy(_STATE["q"], epsilon)


def check_behaviour_model(name, mode, top_k):
    """Fail before any worker starts if the model does not fit this run."""
    _ensemble, spec = load_q_model(name)
    model_k = int(spec.get("top_k", RL.TOP_K))
    if spec["mode"] != mode or model_k != top_k:
        raise SystemExit(f"--behaviour-model {name} was trained with mode {spec['mode']}, "
                         f"K={model_k}; this run is mode {mode}, K={top_k}")


def _evaluate(schedule):
    s, rooms, ts, env = (_STATE[k] for k in ("sections", "rooms", "timeslots", "env"))
    schedule = finalize_schedule(schedule, s, ts, env.cache, rooms=rooms)
    return {
        "fitness": calculate_fitness(schedule, rooms, sections=s, timeslots=ts,
                                     valid_timeslot_cache=env.cache),
        "hard": count_hard_conflicts(schedule, rooms),
        "unscheduled": len(s) - count_scheduled_sections(schedule, s),
    }


def _episode(job):
    seed, epsilon, out_dir = job
    env = _STATE["env"]
    t0 = time.time()
    log = RL.EpisodeLog(len(env.features), env.top_k)
    schedule = env.run(_behaviour_policy(epsilon), seed=seed, log=log)
    result = _evaluate(schedule)
    arrays = log.arrays()
    np.savez_compressed(out_dir / f"seed_{seed:04d}.npz", **arrays,
                        baseline=env.min_costs[arrays["step"]].astype(np.float32),
                        seed=seed, epsilon=epsilon, behaviour=_STATE["behaviour"], **result)
    return {"seed": seed, "behaviour": _STATE["behaviour"], "seconds": round(time.time() - t0, 2),
            "return": float(arrays["r"].sum()),
            "explored": float(np.mean(arrays["a"] > 0)), **result}


def replay_check(mode, seed, data_dir):
    """Replay a logged episode's chosen actions and confirm the same candidates
    appear and the same fitness comes out."""
    data = np.load(data_dir / f"seed_{seed:04d}.npz")
    _init(mode, data["X"].shape[1])
    actions = iter(data["a"][data["a"] >= 0])
    log = RL.EpisodeLog(len(_STATE["env"].features), _STATE["env"].top_k)
    schedule = _STATE["env"].run(lambda X, rng: int(next(actions)), seed=seed, log=log)
    replay = log.arrays()
    result = _evaluate(schedule)
    same = all(np.array_equal(replay[k], data[k]) for k in ("cand_room", "cand_ts", "a", "r", "X"))
    print(json.dumps({"seed": seed, "candidates_and_features_identical": bool(same),
                      "logged_fitness": float(data["fitness"]), **result}))
    return same and abs(result["fitness"] - float(data["fitness"])) < 1e-12


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("xgb", "noxgb"), default="xgb")
    parser.add_argument("--seeds", default="1001-1100")
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    parser.add_argument("--top-k", type=int, default=RL.TOP_K)
    parser.add_argument("--data-tag", default="",
                        help="suffix for the data folder, e.g. _k5 -> ml/data/rl/xgb_k5")
    parser.add_argument("--behaviour-model",
                        help="explore around this Q model's choice instead of the static "
                             "ranker's (a name in ml/models/rl/)")
    parser.add_argument("--check", type=int, help="replay this logged seed instead")
    args = parser.parse_args()
    out_dir = DATA_DIR / f"{args.mode}{args.data_tag}"

    if args.check is not None:
        raise SystemExit(0 if replay_check(args.mode, args.check, out_dir) else 1)

    if args.behaviour_model:
        check_behaviour_model(args.behaviour_model, args.mode, args.top_k)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(seed, args.epsilon, out_dir) for seed in parse_seeds(args.seeds)]
    summary = []
    with mp.Pool(args.workers, initializer=_init,
                 initargs=(args.mode, args.top_k, args.behaviour_model)) as pool:
        for row in pool.imap_unordered(_episode, jobs):
            print(json.dumps(row), flush=True)
            summary.append(row)
    summary.sort(key=lambda row: row["seed"])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    fits = [row["fitness"] for row in summary]
    print(f"{len(fits)} episodes | fitness mean {np.mean(fits):.4f} "
          f"min {min(fits):.4f} max {max(fits):.4f} | hard {sum(r['hard'] for r in summary)} "
          f"| unscheduled {sum(r['unscheduled'] for r in summary)}")


if __name__ == "__main__":
    main()
