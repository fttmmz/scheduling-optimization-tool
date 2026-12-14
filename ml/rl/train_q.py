"""Train the Q-function: return regression, then fitted Q iteration (FQI).

Reads the episodes from collect_episodes.py (ml/data/rl/<mode>/) and writes
models the scheduler loads by name (ml/models/rl/<name>.json + .spec.json):

  return_<mode>         target = discounted return-to-go of the behaviour policy
  fqi_<mode>_k<k>       FQI iteration k, warm-started from return_<mode>
  fqi_<mode>            the chosen FQI iteration (see choose_iteration)
  report_<mode>.json    held-out diagnostics for every model

FQI: y_t = r_t + gamma * max_a' Q_{k-1}(X[t+1][a']), 0 after the last
decision; a decision with no allowed action passes its reward straight through
(V(t) = r_t + gamma V(t+1)). Targets are clipped to [r_min / (1 - gamma), 0]
since every reward is <= 0. Starting from the return regression instead of 0
means 5 iterations refine a full-horizon estimate rather than reach only 5
decisions ahead.

--shaped trains on the reward minus each section's contention-free minimum
cost (the logged `baseline`). That is a constant per decision, independent of
the actions, so it shifts every episode's return by the same amount and leaves
the optimal policy unchanged. What it removes is noise: unshaped, the return of
decision t sums ~1/(1-gamma) later sections' own, mostly unavoidable costs;
shaped, it is 0 on ~98% of decisions and counts only the excess that contention
(or the scorer's preference) caused.

Held-out episodes are split by seed (HOLDOUT_SEEDS, the same 20 for every model).

    python ml/rl/train_q.py --mode xgb
    python ml/rl/train_q.py --mode noxgb
    python ml/rl/train_q.py --mode xgb --shaped --gamma 0.99 --tag _s99
    python ml/rl/train_q.py --mode xgb --iterations 0 ...   # return regression only
    python ml/rl/train_q.py --mode xgb --data-tag _it1,_it2 ...  # pooled folders
    python ml/rl/train_q.py --mode xgb --double --train-seeds 1001-1080   # Double FQI

--double trains Double FQI instead (van Hasselt 2010; MushroomRL's DoubleFQI):
two models on two halves of the training episodes (even / odd seed), each
warm-started from its own half's return regression. Model A's target takes the
next decision's best candidate by A and its value by B, and vice versa, so a
model's noise is never maximised over by itself. The policy is the mean of the
pair. Writes dfqi_<mode><tag>_k<k> (+ _a, _b) and report_dfqi_<mode><tag>.json
only; the return_ and fqi_ models are not touched.

--credit related replaces the return with a credit-assignment target (no
bootstrapping, no discount): decision t at cell (room R, hour H) is charged,
for every later section j that could have used R at H and would have paid less
there than it did, the difference:

    y_t = r_t - sum_j max(0, cost_j(what j got) - cost_j(R, H))

Only direct displacement is counted, several decisions may be charged for the
same j, and the target is a heuristic, not a return. Writes credit_<mode><tag>
and report_credit_<mode><tag>.json only.

    python ml/rl/train_q.py --mode xgb --credit related --max-depth 3 --tag _d3         --train-seeds 1001-1080

--cold-start trains pure FQI (Ernst, Geurts and Wehenkel 2005) instead: Q_0 = 0, no return regression is
trained or used, and the chosen model is the last iteration (a fixed N, no early stopping). Writes
fqi_<mode><tag>_k<k>, fqi_<mode><tag> and report_<mode><tag>.json.

    python ml/rl/train_q.py --mode xgb --cold-start --iterations 60 --max-depth 3 --tag _pure80         --train-episodes 80

--drop-features a,b,c trains without those columns (an ablation). They are cut
right after loading, so every target and diagnostic sees the same inputs; the
spec records them and rl_scheduler feeds the model the other columns.
"""
import argparse
import bisect
import json
import re
import time
from collections import defaultdict

import numpy as np
import xgboost

from common import DATA_DIR, MODEL_DIR, load_data, parse_seeds

from backend.Optimization.Algorithims import rl_scheduler as RL  # noqa: E402

GAMMA = 0.95
ITERATIONS = 5
# Held-out episodes, by seed. Fixed rather than "the last 20%" so adding
# episodes never changes what the models are checked against.
HOLDOUT_SEEDS = "1081-1100"
STABLE_CHANGE = 0.01      # argmax changed on < 1% of decisions: converged
# The project's room ranker (ml/train_ranker.py) uses learning_rate 0.05,
# max_depth 6, subsample 0.8; these match it, with fewer trees since this is a
# plain regression on ~200k rows. Fixed before any result was seen; the
# sensitivity sweep in ml/RL_SCHEDULER_METHODS.md varies each one.
XGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                  random_state=0, tree_method="hist", n_jobs=8)


def load_episodes(data_dir, shaped=False):
    episodes = []
    for path in sorted(data_dir.glob("seed_*.npz")):
        data = np.load(path)
        ep = {k: data[k] for k in ("X", "mask", "a", "r", "step", "cand_room", "cand_ts")
              if k in data.files} | {"seed": int(data["seed"])}
        if shaped:
            ep["r"] = ep["r"] + data["baseline"]
        episodes.append(ep)
    if not episodes:
        raise SystemExit(f"No episodes in {data_dir}; run collect_episodes.py first")
    return episodes


def check_pool(episodes):
    """Episodes pooled from several data folders must be distinct and alike."""
    seeds = [ep["seed"] for ep in episodes]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("The same episode seed appears in more than one data folder")
    shapes = {ep["X"].shape[1:] for ep in episodes}
    if len(shapes) > 1:
        raise SystemExit(f"Data folders differ in K or feature count: {sorted(shapes)}")


def returns_to_go(r, gamma):
    g = np.zeros(len(r), dtype=np.float64)
    running = 0.0
    for t in range(len(r) - 1, -1, -1):
        running = r[t] + gamma * running
        g[t] = running
    return g


def immediate_cost(X):
    """The reward rl_scheduler charges, negated, for every candidate row."""
    i = FEATURE_INDEX
    return (X[..., i["room_soft"]] + X[..., i["time_soft"]]
            + (1.0 - X[..., i["guideline_fit"]]) * RL.TIMESLOT_GUIDELINE_PENALTY)


def chosen_rows(ep):
    """(features of the chosen action, step index) for decisions that had one."""
    steps = np.nonzero(ep["a"] >= 0)[0]
    return ep["X"][steps, ep["a"][steps]], steps


def predict_all(booster, ep):
    """Q of every candidate, (N, K), -inf where the mask is off."""
    n, k, f = ep["X"].shape
    q = booster.inplace_predict(ep["X"].reshape(n * k, f)).reshape(n, k)
    return np.where(ep["mask"], q, -np.inf)


def state_values(q_all, ep, gamma, q_eval=None):
    """V(t) = max_a Q(t, a); a step with no action passes r_t + gamma V(t+1).

    With q_eval (Double FQI) the best candidate is chosen by q_all but valued
    by q_eval: V(t) = q_eval(t, argmax_a q_all(t, a)).
    """
    q_eval = q_all if q_eval is None else q_eval
    v = q_eval[np.arange(len(q_all)), q_all.argmax(axis=1)]
    has_action = ep["mask"].any(axis=1)
    following = 0.0
    for t in range(len(v) - 1, -1, -1):
        if not has_action[t]:
            v[t] = ep["r"][t] + gamma * following
        following = v[t]
    return v


def fqi_targets(ep, v, gamma, lower):
    """y_t = r_t + gamma V(t+1) for every step (V after the last step is 0)."""
    v_next = np.append(v[1:], 0.0)
    return np.clip(ep["r"] + gamma * v_next, lower, 0.0)


class MeanBooster:
    """Two boosters acting as one, for diagnostics(): the mean of their Q."""

    def __init__(self, boosters):
        self.boosters = boosters

    def inplace_predict(self, X):
        return np.mean([b.inplace_predict(X) for b in self.boosters], axis=0)


class ZeroQ:
    """Q_0 = 0 for every candidate: the starting point of pure FQI."""

    def inplace_predict(self, X):
        return np.zeros(len(X), dtype=np.float32)


def fit(X, y):
    model = xgboost.XGBRegressor(**XGB_PARAMS)
    model.fit(X, y)
    return model.get_booster()


def diagnostics(booster, episodes, gamma, previous_argmax=None):
    """Held-out checks. Returns (metrics, argmax per episode)."""
    mse_return, bellman, n_rows = 0.0, 0.0, 0
    argmaxes, changed, decided, top0 = [], 0, 0, 0
    chosen_cost, static_cost = 0.0, 0.0
    for i, ep in enumerate(episodes):
        q_all = predict_all(booster, ep)
        v = state_values(q_all, ep, gamma)
        rows, steps = chosen_rows(ep)
        q_chosen = booster.inplace_predict(rows)
        g = returns_to_go(ep["r"], gamma)[steps]
        y = (ep["r"] + gamma * np.append(v[1:], 0.0))[steps]
        mse_return += float(((q_chosen - g) ** 2).sum())
        bellman += float(((q_chosen - y) ** 2).sum())
        n_rows += len(steps)

        has = ep["mask"].any(axis=1)
        best = np.where(has, q_all.argmax(axis=1), -1)
        argmaxes.append(best)
        decided += int(has.sum())
        top0 += int((best[has] == 0).sum())
        if previous_argmax is not None:
            changed += int((best[has] != previous_argmax[i][has]).sum())
        # Immediate soft cost of the argmax vs the static favourite (row 0):
        # how much the Q policy pays NOW, expecting to save later. Only the
        # chosen action's reward is logged, so recompute it from the features.
        immediate = immediate_cost(ep["X"])
        idx = np.nonzero(has)[0]
        chosen_cost += float(immediate[idx, best[idx]].sum())
        static_cost += float(immediate[idx, 0].sum())

    metrics = {
        "mse_vs_behaviour_return": mse_return / n_rows,
        "bellman_residual_mse": bellman / n_rows,
        "argmax_is_static_top1": top0 / decided,
        "argmax_changed_vs_previous": (changed / decided) if previous_argmax is not None else None,
        "immediate_cost_per_episode_q": chosen_cost / len(episodes),
        "immediate_cost_per_episode_static": static_cost / len(episodes),
    }
    return metrics, argmaxes


def save(booster, name, mode, extra):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(MODEL_DIR / f"{name}.json"))
    spec = {"mode": mode, "features": RL.feature_names(mode), "top_k": TOP_K_OF_DATA,
            "xgb_params": XGB_PARAMS} | extra
    (MODEL_DIR / f"{name}.spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")


def choose_iteration(history):
    """The first iteration whose argmax moved on < 1% of held-out decisions;
    if the change ever grows again, the last iteration before it grew; else
    the last one."""
    changes = [h["argmax_changed_vs_previous"] for h in history]
    for k, change in enumerate(changes):
        if change is not None and change < STABLE_CHANGE:
            return k
        if k >= 1 and change > changes[k - 1]:
            return k - 1
    return len(history) - 1


def double_fqi(train, held, gamma, lower, iterations, mode, tag, variant):
    """Double FQI; returns the per-iteration diagnostics (see the docstring)."""
    halves = [[ep for ep in train if ep["seed"] % 2 == h] for h in (0, 1)]
    if not all(halves):
        raise SystemExit("--double needs training episodes with both even and odd seeds")
    rows = [[chosen_rows(ep) for ep in half] for half in halves]
    X = [np.concatenate([x for x, _steps in half]) for half in rows]
    models = [fit(X[h], np.concatenate([returns_to_go(ep["r"], gamma)[steps]
                                        for ep, (_x, steps) in zip(halves[h], rows[h])]))
              for h in (0, 1)]
    _metrics, argmax = diagnostics(MeanBooster(models), held, gamma)
    history = []
    for k in range(1, iterations + 1):
        t0 = time.time()
        new = []
        for h in (0, 1):
            own, other = models[h], models[1 - h]
            y = np.concatenate([
                fqi_targets(ep, state_values(predict_all(own, ep), ep, gamma,
                                             q_eval=predict_all(other, ep)),
                            gamma, lower)[steps]
                for ep, (_x, steps) in zip(halves[h], rows[h])
            ])
            new.append(fit(X[h], y))
        models = new
        metrics, argmax = diagnostics(MeanBooster(models), held, gamma, previous_argmax=argmax)
        metrics.update(iteration=k, seconds=round(time.time() - t0, 1))
        history.append(metrics)
        name = f"dfqi_{mode}{tag}_k{k}"
        for half, booster in zip("ab", models):
            save(booster, f"{name}_{half}", mode, {"kind": "double_fqi_member", "iteration": k}
                 | variant)
        spec = {"mode": mode, "features": RL.feature_names(mode), "top_k": TOP_K_OF_DATA,
                "members": [f"{name}_a", f"{name}_b"], "kind": "double_fqi", "iteration": k,
                "xgb_params": XGB_PARAMS} | variant
        (MODEL_DIR / f"{name}.spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
        print(f"double fqi k={k}", json.dumps(metrics), flush=True)
    return history


def decision_cells(mode, top_k):
    """Per decision index: ({room id: room cost}, {timeslot id: hour cost}), the
    static costs of the environment the episodes were logged in. A cell's cost
    is room cost + hour cost, exactly the reward rl_scheduler charges."""
    sections, rooms, timeslots = load_data()
    env = RL.SchedulingEnv(sections, timeslots, rooms, mode=mode, top_k=top_k)
    return [(dict(zip(d.room_ids, d.room_soft.tolist())), dict(zip(d.ts_ids, d.ts_cost.tolist())))
            for d in env.decisions]


def related_credit_targets(ep, cells, tolerance=1e-4):
    """The --credit related target of every row (see the docstring), and how
    many rows were charged anything."""
    steps = ep["step"]
    paid = -ep["r"].astype(np.float64)          # an unscheduled row paid the unscheduled price
    rows_by_room = defaultdict(list)            # rows (in decision order) listing each room
    for row, step in enumerate(steps):
        for room_id in cells[step][0]:
            rows_by_room[room_id].append(row)

    y = ep["r"].astype(np.float64)
    charged = 0
    for row in np.nonzero(ep["a"] >= 0)[0]:
        room_id = int(ep["cand_room"][row, ep["a"][row]])
        ts_id = int(ep["cand_ts"][row, ep["a"][row]])
        later = rows_by_room[room_id]
        loss = 0.0
        for j in later[bisect.bisect_right(later, row):]:
            room_cost, ts_cost = cells[steps[j]]
            if ts_id in ts_cost:
                saving = paid[j] - (room_cost[room_id] + ts_cost[ts_id])
                if saving > tolerance:
                    loss += saving
        if loss > 0:
            y[row] -= loss
            charged += 1
    return y, charged


def train_related_credit(train, held, gamma, mode, tag, variant):
    """Fit the --credit related target; returns the report entry."""
    t0 = time.time()
    cells = decision_cells(mode, TOP_K_OF_DATA)
    X_train, y_train, charged, decided, charge = [], [], 0, 0, 0.0
    for ep in train:
        y, n = related_credit_targets(ep, cells)
        rows, steps = chosen_rows(ep)
        X_train.append(rows)
        y_train.append(y[steps])
        charged += n
        decided += len(steps)
        charge += float((ep["r"][steps] - y[steps]).sum())
    booster = fit(np.concatenate(X_train), np.concatenate(y_train))
    metrics, _ = diagnostics(booster, held, gamma)
    metrics.update(seconds=round(time.time() - t0, 1), share_charged=charged / decided,
                   mean_charge_per_episode=charge / len(train))
    save(booster, f"credit_{mode}{tag}", mode, {"kind": "related_credit"} | variant)
    print("related credit", json.dumps(metrics), flush=True)
    return metrics


FEATURE_INDEX = {}
TOP_K_OF_DATA = RL.TOP_K


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("xgb", "noxgb"), default="xgb")
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--double", action="store_true", help="train Double FQI instead")
    parser.add_argument("--drop-features", default="",
                        help="comma list of features to train without (ablation)")
    parser.add_argument("--credit", choices=("none", "related"), default="none",
                        help="related: the related-section credit target instead of the return")
    parser.add_argument("--cold-start", action="store_true",
                        help="pure FQI: Q_0 = 0 and the last iteration is the model")
    parser.add_argument("--shaped", action="store_true",
                        help="subtract each section's contention-free minimum cost")
    parser.add_argument("--tag", default="", help="suffix for the model names")
    parser.add_argument("--holdout-seeds", default=HOLDOUT_SEEDS)
    parser.add_argument("--data-tag", default="",
                        help="read ml/data/rl/<mode><data-tag>; a comma list pools several")
    parser.add_argument("--n-estimators", type=int, default=XGB_PARAMS["n_estimators"])
    parser.add_argument("--learning-rate", type=float, default=XGB_PARAMS["learning_rate"])
    parser.add_argument("--max-depth", type=int, default=XGB_PARAMS["max_depth"])
    parser.add_argument("--train-seeds", default="",
                        help="train only on these episode seeds, e.g. 1101-1180 (a repeat)")
    parser.add_argument("--train-episodes", type=int, default=0,
                        help="train on only the first N non-held-out episodes (learning curve)")
    args = parser.parse_args()
    gamma, tag = args.gamma, args.tag
    if re.search(r"_k\d+$", tag):
        # fqi_<mode><tag> would collide with another run's fqi_<mode>_k<k>.
        raise SystemExit(f"--tag {tag!r} must not end in _k<number>")
    variant = {"gamma": gamma, "shaped": args.shaped}
    names = RL.feature_names(args.mode)
    dropped = [name for name in args.drop_features.split(",") if name]
    unknown = sorted(set(dropped) - set(names))
    if unknown:
        raise SystemExit(f"--drop-features: {unknown} are not {args.mode} features")
    needed = sorted(set(dropped) & {"room_soft", "time_soft", "guideline_fit"})
    if needed:
        raise SystemExit(f"--drop-features: {needed} are needed by the diagnostics")
    kept = [i for i, name in enumerate(names) if name not in dropped]
    if dropped:
        variant["dropped"] = dropped
    FEATURE_INDEX.update({names[i]: column for column, i in enumerate(kept)})

    XGB_PARAMS.update(n_estimators=args.n_estimators, learning_rate=args.learning_rate,
                      max_depth=args.max_depth)
    episodes = []
    for data_tag in args.data_tag.split(","):
        episodes += load_episodes(DATA_DIR / f"{args.mode}{data_tag}", shaped=args.shaped)
    if dropped:
        for ep in episodes:
            ep["X"] = ep["X"][:, :, kept]
    check_pool(episodes)
    global TOP_K_OF_DATA
    TOP_K_OF_DATA = int(episodes[0]["X"].shape[1])
    episodes.sort(key=lambda ep: ep["seed"])
    held_seeds = set(parse_seeds(args.holdout_seeds))
    held = [ep for ep in episodes if ep["seed"] in held_seeds]
    train = [ep for ep in episodes if ep["seed"] not in held_seeds]
    if args.train_seeds:
        wanted = set(parse_seeds(args.train_seeds))
        train = [ep for ep in train if ep["seed"] in wanted]
    if args.train_episodes:
        train = train[:args.train_episodes]
    if not held or not train:
        raise SystemExit("Empty train or held-out set; check --holdout-seeds")
    r_min = min(float(ep["r"].min()) for ep in episodes)
    lower = min(r_min, RL.UNSCHEDULED_REWARD) / (1 - gamma)
    print(f"{args.mode}: {len(train)} train / {len(held)} held-out episodes, "
          f"F={episodes[0]['X'].shape[2]}, target clip [{lower:.0f}, 0]", flush=True)

    if args.credit == "related":
        variant = variant | {"credit": "related"}
        report = {"mode": args.mode, **variant, "train_seeds": [ep["seed"] for ep in train],
                  "heldout_seeds": [ep["seed"] for ep in held],
                  "related_credit": train_related_credit(train, held, gamma, args.mode, tag,
                                                         variant)}
        (MODEL_DIR / f"report_credit_{args.mode}{tag}.json").write_text(
            json.dumps(report, indent=1), encoding="utf-8")
        return

    if args.double:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        report = {"mode": args.mode, **variant, "double": True,
                  "train_seeds": [ep["seed"] for ep in train],
                  "heldout_seeds": [ep["seed"] for ep in held],
                  "double_fqi": double_fqi(train, held, gamma, lower, args.iterations,
                                           args.mode, tag, variant)}
        (MODEL_DIR / f"report_dfqi_{args.mode}{tag}.json").write_text(
            json.dumps(report, indent=1), encoding="utf-8")
        return

    X_train = np.concatenate([chosen_rows(ep)[0] for ep in train])
    report = {"mode": args.mode, **variant, "train_seeds": [ep["seed"] for ep in train],
              "heldout_seeds": [ep["seed"] for ep in held], "train_rows": len(X_train)}

    if args.cold_start:
        # Pure FQI: Q_0 = 0, so iteration 1 fits the immediate reward.
        variant["cold_start"] = True
        previous, argmax = ZeroQ(), None
    else:
        # 1. Return regression: Monte-Carlo Q of the behaviour policy.
        t0 = time.time()
        y_train = np.concatenate([returns_to_go(ep["r"], gamma)[chosen_rows(ep)[1]]
                                  for ep in train])
        booster = fit(X_train, y_train)
        metrics, argmax = diagnostics(booster, held, gamma)
        metrics["seconds"] = round(time.time() - t0, 1)
        report["return_regression"] = metrics
        save(booster, f"return_{args.mode}{tag}", args.mode, {"kind": "return_regression"} | variant)
        print("return regression", json.dumps(metrics), flush=True)
        previous = booster

    # 2. FQI, warm-started from the return regression (or from 0 with --cold-start).
    history = []
    for k in range(1, args.iterations + 1):
        t0 = time.time()
        y_train = np.concatenate([
            fqi_targets(ep, state_values(predict_all(previous, ep), ep, gamma), gamma, lower)
            [chosen_rows(ep)[1]]
            for ep in train
        ])
        booster = fit(X_train, y_train)
        metrics, argmax = diagnostics(booster, held, gamma, previous_argmax=argmax)
        metrics["iteration"] = k
        metrics["seconds"] = round(time.time() - t0, 1)
        history.append(metrics)
        save(booster, f"fqi_{args.mode}{tag}_k{k}", args.mode, {"kind": "fqi", "iteration": k} | variant)
        print(f"fqi k={k}", json.dumps(metrics), flush=True)
        previous = booster

    report["fqi"] = history
    # --iterations 0 trains the return regression only (ml/rl/iterate.py).
    if history:
        chosen = len(history) - 1 if args.cold_start else choose_iteration(history)
        chosen_k = history[chosen]["iteration"]
        for suffix in (".json", ".spec.json"):
            src = MODEL_DIR / f"fqi_{args.mode}{tag}_k{chosen_k}{suffix}"
            (MODEL_DIR / f"fqi_{args.mode}{tag}{suffix}").write_bytes(src.read_bytes())
        report["fqi_chosen_iteration"] = chosen_k
    (MODEL_DIR / f"report_{args.mode}{tag}.json").write_text(json.dumps(report, indent=1),
                                                        encoding="utf-8")
    if history:
        print(f"chosen FQI iteration: {chosen_k}")


if __name__ == "__main__":
    main()
