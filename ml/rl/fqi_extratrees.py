"""Pure fitted Q iteration with frozen totally randomized trees, run to convergence.

Pure FQI with XGBoost (train_q.py --cold-start) does not converge: boosted trees are not averagers, so the
Bellman update is not a contraction and the iterates keep oscillating. This is
FQI as Ernst, Geurts and Wehenkel (2005) set it up for a convergence guarantee:

  * the regressor is an ensemble of TOTALLY RANDOMIZED trees (extra-trees with K = 1: each split takes a
    random feature and a random cut point), grown on the inputs alone, so the structure does not depend
    on the targets;
  * the structure is grown ONCE and frozen; every iteration only refills each leaf with the mean target of
    the training rows that fall in it. Q(x) is then a fixed weighted average of training targets (an
    averager), so the update y = clip(r + gamma max_a' Q(s', a')) is a gamma-contraction in the sup norm and
    the iterates converge (Gordon 1995; Ernst et al. 2005, section 4);
  * Q_0 = 0, no return regression; iterate until no Q value moves by more than TOL (cap MAX_ITERATIONS).

Every setting below was fixed before any result was seen. The converged model is written in the subset of
xgboost's JSON format that rl_scheduler.TreeEnsemble reads (the trees' splits and leaf values; a sklearn
"x <= t" split becomes "x < next float32 above t"), so the production loader runs it unchanged; the export is
checked against the forest's own predictions. xgboost itself cannot load these files.

    python ml/rl/fqi_extratrees.py --tag _et80 --train-episodes 80
    python ml/rl/fqi_extratrees.py --tag _et280 --train-seeds 1001-1080,1101-1300

Writes fqiet_xgb<tag>.json / .spec.json and report_fqiet_xgb<tag>.json in RL_MODEL_DIR.
"""
import argparse
import json
import math
import time

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from common import DATA_DIR, MODEL_DIR, parse_seeds
import train_q as TQ

from backend.Optimization.Algorithims import rl_scheduler as RL  # noqa: E402

MODE = "xgb"
GAMMA = TQ.GAMMA                 # 0.95, as every RL model in this work
N_TREES = 50                     # Ernst et al.'s M
SPLIT_FRACTION = 1000            # n_min = rows / 1000 (Ernst's minimum size of a node that may be split);
                                 # bounds the deployed file's size
TOL = 0.01                       # converged: no Q value moved by more than this (soft-penalty units)
MAX_ITERATIONS = 500
SEED = 0
CHUNK = 500_000


class FrozenForest:
    """Totally randomized trees with frozen structure; leaf values are refilled each iteration."""

    def __init__(self, X, n_min):
        # n_min limits the node that may be split, not the leaf (as in Ernst et al.): with one random
        # feature and cut per split, a minimum LEAF size would reject unlucky cuts and leave stumps.
        # The trees are grown on a continuous placeholder target, never on Q targets: with K = 1 the
        # target plays no part in choosing a split, and a target with no ties means no node stops early
        # for holding equal values -- Ernst et al. (2005, section 5.3.8) do not stop totally randomized
        # trees there, "because it can not be assumed that these elements would still have the same value
        # in subsequent iterations". The structure therefore depends on X, n_min and the seed only.
        placeholder = np.random.default_rng(SEED).random(len(X))
        self.et = ExtraTreesRegressor(n_estimators=N_TREES, max_features=1, min_samples_split=n_min,
                                      bootstrap=False, random_state=SEED, n_jobs=8).fit(X, placeholder)
        self.trees = [e.tree_ for e in self.et.estimators_]
        if max(t.node_count for t in self.trees) >= 2 ** 16:
            raise SystemExit("trees too large for uint16 node ids; raise n_min")
        self.values = [np.zeros(t.node_count) for t in self.trees]     # Q_0 = 0

    def leaf_ids(self, X):
        """(trees, rows) uint16 leaf node index of every row in every tree."""
        out = np.empty((N_TREES, len(X)), dtype=np.uint16)
        for lo in range(0, len(X), CHUNK):
            out[:, lo:lo + CHUNK] = self.et.apply(X[lo:lo + CHUNK]).T
        return out

    def predict(self, ids):
        q = np.zeros(ids.shape[1], dtype=np.float64)
        for t in range(N_TREES):
            q += self.values[t][ids[t]]
        return q / N_TREES

    def refill(self, ids, y):
        """Each leaf := mean target of the training rows in it (every leaf holds at least one)."""
        for t in range(N_TREES):
            n = self.trees[t].node_count
            sums = np.bincount(ids[t], weights=y, minlength=n)
            counts = np.bincount(ids[t], minlength=n)
            self.values[t] = np.divide(sums, counts, out=np.zeros(n), where=counts > 0)


def stack(episodes):
    """All candidate rows of the episodes, flattened, with each episode's offset."""
    offsets = np.cumsum([0] + [ep["X"].shape[0] * ep["X"].shape[1] for ep in episodes])
    X = np.concatenate([ep["X"].reshape(-1, ep["X"].shape[2]) for ep in episodes])
    return X, offsets


def per_episode(q, offsets, episodes):
    """Q of every candidate, (N, K) per episode, -inf where the mask is off."""
    out = []
    for i, ep in enumerate(episodes):
        n, k = ep["mask"].shape
        out.append(np.where(ep["mask"], q[offsets[i]:offsets[i + 1]].reshape(n, k), -np.inf))
    return out


def chosen_index(offsets, episodes):
    """Flat row index of each episode's chosen candidates (decisions that had one)."""
    idx = []
    for i, ep in enumerate(episodes):
        steps = np.nonzero(ep["a"] >= 0)[0]
        idx.append(offsets[i] + steps * ep["mask"].shape[1] + ep["a"][steps])
    return np.concatenate(idx)


def targets(q_eps, episodes, lower):
    return np.concatenate([
        TQ.fqi_targets(ep, TQ.state_values(q, ep, GAMMA), GAMMA, lower)[np.nonzero(ep["a"] >= 0)[0]]
        for q, ep in zip(q_eps, episodes)])


def argmaxes(q_eps):
    return [np.where(np.isfinite(q).any(axis=1), q.argmax(axis=1), -1) for q in q_eps]


def export(forest, path):
    """The forest in the xgboost-JSON subset rl_scheduler.TreeEnsemble reads: Q = sum of leaf / N_TREES."""
    trees = []
    for t, tree in enumerate(forest.trees):
        leaf = tree.children_left < 0
        cond = np.empty(tree.node_count, dtype=np.float32)
        for n in range(tree.node_count):
            if leaf[n]:
                cond[n] = forest.values[t][n] / N_TREES
            else:
                # sklearn: left if float32(x) <= t (t float64). TreeEnsemble: left if x < c (float32).
                down = np.float32(tree.threshold[n])
                if down > tree.threshold[n]:
                    down = np.nextafter(down, np.float32(-np.inf))
                cond[n] = np.nextafter(down, np.float32(np.inf))
        trees.append({
            "left_children": tree.children_left.tolist(),
            "right_children": tree.children_right.tolist(),
            "split_indices": np.where(leaf, 0, tree.feature).tolist(),
            "split_conditions": cond.tolist(),
            "default_left": [1] * tree.node_count,
        })
    model = {"learner": {
        "gradient_booster": {"name": "gbtree", "model": {"trees": trees}},
        "objective": {"name": "reg:squarederror"},
        "learner_model_param": {"base_score": "0", "num_feature": str(forest.trees[0].n_features)},
    }, "note": "fitted Q iteration, frozen totally randomized trees (ml/rl/fqi_extratrees.py); "
               "not loadable by xgboost"}
    path.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", required=True)
    parser.add_argument("--train-seeds", default="")
    parser.add_argument("--train-episodes", type=int, default=0)
    args = parser.parse_args()

    episodes = sorted(TQ.load_episodes(DATA_DIR / MODE), key=lambda ep: ep["seed"])
    held_seeds = set(parse_seeds(TQ.HOLDOUT_SEEDS))
    held = [ep for ep in episodes if ep["seed"] in held_seeds]
    train = [ep for ep in episodes if ep["seed"] not in held_seeds]
    if args.train_seeds:
        wanted = set(parse_seeds(args.train_seeds))
        train = [ep for ep in train if ep["seed"] in wanted]
    if args.train_episodes:
        train = train[:args.train_episodes]
    r_min = min(float(ep["r"].min()) for ep in train + held)
    lower = min(r_min, RL.UNSCHEDULED_REWARD) / (1 - GAMMA)

    t0 = time.time()
    X_all, offsets = stack(train)
    chosen = chosen_index(offsets, train)
    n_min = max(2, math.ceil(len(chosen) / SPLIT_FRACTION))
    forest = FrozenForest(X_all[chosen], n_min)
    ids = forest.leaf_ids(X_all)
    del X_all
    X_held, held_offsets = stack(held)
    held_ids = forest.leaf_ids(X_held)
    ids_chosen = ids[:, chosen]
    nodes = [t.node_count for t in forest.trees]
    print(f"{len(train)} train / {len(held)} held-out episodes, {len(chosen)} training rows, "
          f"n_min {n_min}, nodes per tree {min(nodes)}-{max(nodes)}, "
          f"setup {time.time() - t0:.0f}s", flush=True)

    q = forest.predict(ids)                       # Q_0 = 0
    mask = np.concatenate([ep["mask"].ravel() for ep in train])
    previous = argmaxes(per_episode(forest.predict(held_ids), held_offsets, held))
    history = []
    for k in range(1, MAX_ITERATIONS + 1):
        y = targets(per_episode(q, offsets, train), train, lower)
        forest.refill(ids_chosen, y)
        q_new = forest.predict(ids)
        delta = float(np.abs(q_new - q)[mask].max())
        q = q_new
        held_q = per_episode(forest.predict(held_ids), held_offsets, held)
        best = argmaxes(held_q)
        decided = sum(int((b >= 0).sum()) for b in best)
        changed = sum(int(((b != p) & (b >= 0)).sum()) for b, p in zip(best, previous)) / decided
        top1 = sum(int((b == 0).sum()) for b in best) / decided
        bellman = float(np.mean(np.concatenate([
            (np.where(ep["a"] >= 0, hq[np.arange(len(hq)), np.maximum(ep["a"], 0)], 0.0)
             - (ep["r"] + GAMMA * np.append(TQ.state_values(hq, ep, GAMMA)[1:], 0.0)))[ep["a"] >= 0] ** 2
            for hq, ep in zip(held_q, held)])))
        previous = best
        history.append({"iteration": k, "max_q_change": delta, "argmax_changed_vs_previous": changed,
                        "argmax_is_static_top1": top1, "heldout_bellman_residual_mse": bellman})
        if k <= 5 or k % 10 == 0 or delta < TOL:
            print(f"k={k:3d} max|dQ| {delta:9.4f}  argmax changed {changed:.4f}  top1 {top1:.3f}  "
                  f"bellman {bellman:.3f}  {time.time() - t0:.0f}s", flush=True)
        if delta < TOL:
            break

    name = f"fqiet_{MODE}{args.tag}"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{name}.json"
    export(forest, path)
    spec = {"mode": MODE, "features": RL.feature_names(MODE), "top_k": int(train[0]["X"].shape[1]),
            "kind": "fqi_frozen_extratrees", "gamma": GAMMA, "shaped": False, "cold_start": True,
            "n_trees": N_TREES, "max_features": 1, "min_samples_split": n_min, "tol": TOL,
            "iterations": len(history), "converged": history[-1]["max_q_change"] < TOL}
    path.with_name(f"{name}.spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")

    # The exported file must reproduce the forest exactly.
    sample = X_held[:: max(1, len(X_held) // 200_000)]
    exported = RL.TreeEnsemble(path).predict(sample)
    direct = forest.predict(forest.leaf_ids(sample))
    gap = float(np.abs(exported - direct).max())
    report = {"spec": spec, "train_seeds": [ep["seed"] for ep in train],
              "heldout_seeds": [ep["seed"] for ep in held], "training_rows": int(len(chosen)),
              "export_max_abs_error": gap, "file_bytes": path.stat().st_size,
              "seconds": round(time.time() - t0), "history": history}
    (MODEL_DIR / f"report_fqiet_{MODE}{args.tag}.json").write_text(json.dumps(report, indent=1),
                                                                   encoding="utf-8")
    print(f"{name}: {len(history)} iterations, converged {spec['converged']}, export error {gap:.2e}, "
          f"file {path.stat().st_size / 1e6:.1f} MB")
    if gap > 1e-3:
        raise SystemExit("exported model does not reproduce the forest")


if __name__ == "__main__":
    main()
