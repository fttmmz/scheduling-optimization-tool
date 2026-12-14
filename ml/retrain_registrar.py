"""Retrain the room ranker on the FINAL BUILD (registrar practice active), into separate folders.

The ranker in ml/models/ and the table ml/data/hybrid/room_scores.csv were built on the old model (466
slots, generic room rules, slot-ID clashes). This re-runs the same pipeline -- collect_hybrid_traces.py,
build_trace_labels.py, train_ranker.py, export_room_scores.py -- with the practice active, writing

    ml/data_registrar/traces/hybrid/seed_NN.json     hybrid runs on the final build
    ml/data_registrar/hybrid/*_candidates.csv        candidate groups and trace labels
    ml/models_registrar/*.json                       the rankers + training_report.json
    ml/data_registrar/hybrid/room_scores.csv         the score table (read by ml_greedy via ML_DATA_DIR)

and touching nothing in ml/data or ml/models.

    .venv311/Scripts/python.exe ml/retrain_registrar.py traces --workers 8
    .venv311/Scripts/python.exe ml/retrain_registrar.py labels
    .venv311/Scripts/python.exe ml/retrain_registrar.py train
    .venv311/Scripts/python.exe ml/retrain_registrar.py export
    .venv311/Scripts/python.exe ml/retrain_registrar.py xfit

Use the result with ML_DATA_DIR=<repo>/ml/data_registrar (ml_greedy's default source is "hybrid").
"""
import argparse
import json
import multiprocessing as mp
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ml"))

DATA = ROOT / "ml" / "data_registrar"
MODELS = ROOT / "ml" / "models_registrar"
TRACES = DATA / "traces" / "hybrid"
HYBRID = DATA / "hybrid"
_STATE = {}


def _init():
    import registrar_env
    registrar_env.activate()                    # before anything builds a candidate list
    import build_ranking_dataset as B
    from backend.Optimization.evaluation import build_timeslot_guideline_cache
    sections, rooms, timeslots, _manual = B.load_data()
    _STATE.update(sections=sections, rooms=rooms, timeslots=timeslots,
                  cache=build_timeslot_guideline_cache(sections, timeslots))


def _trace(seed):
    import collect_hybrid_traces as T
    path = TRACES / f"seed_{seed:02d}.json"
    if path.exists():
        return f"seed {seed}: exists"
    s = _STATE
    trace = T.run_one(seed, s["sections"], s["timeslots"], s["rooms"], s["cache"])
    path.write_text(json.dumps(trace), encoding="utf-8")
    return (f"seed {seed}: {trace['runtime_s']}s hard={trace['hard_conflicts']} "
            f"unscheduled={trace['unscheduled']} fitness={trace['fitness']:.4f}")


def traces(args):
    from backend.Optimization.benchmark_seeds import SEEDS
    TRACES.mkdir(parents=True, exist_ok=True)
    seeds = args.seeds or list(SEEDS)
    with mp.Pool(args.workers, initializer=_init, maxtasksperchild=4) as pool:
        for line in pool.imap_unordered(_trace, seeds):
            print("[traces]", line, flush=True)


def labels(_args):
    import registrar_env
    registrar_env.activate()
    import build_trace_labels
    HYBRID.mkdir(parents=True, exist_ok=True)
    sys.argv = ["build_trace_labels.py", "--trace-dir", str(TRACES), "--out-dir", str(HYBRID)]
    build_trace_labels.main()


def train(_args):
    import train_ranker
    sys.argv = ["train_ranker.py", "--data-dir", str(HYBRID), "--model-dir", str(MODELS)]
    train_ranker.main()


def export(_args):
    import export_room_scores
    export_room_scores.SOURCES["trace"] = ("ml/data_registrar/hybrid", "ml/models_registrar",
                                           "room_trace_ranker.json")
    sys.argv = ["export_room_scores.py", "--source", "trace"]
    export_room_scores.main()


def xfit(args):
    """Cross-fitted room scores: every course is scored by a model that never saw it.

    export() applies ONE model (trained on 70% of the courses) to all of them, so most sections are scored
    in-sample -- fine for a fixed timetable, but it flatters the ranker. Here the courses are split into
    FOLDS groups (shuffled, seed 0); each group is scored by a model fitted on the other groups, with
    train_ranker's parameters and the tree count the main training selected. Written as
    room_scores_xfit.csv, ml_greedy's "hybrid_xfit" source.
    """
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    import train_ranker as TR

    TR.DATA_DIR = HYBRID
    df = TR.load("room")
    spec = json.loads((MODELS / "room_feature_spec.json").read_text())
    trees = json.loads((MODELS / "training_report.json").read_text())["room"]["trace"]["trees"]
    X = TR.encode(df, spec)
    courses = np.array(sorted(df["m_course_id"].unique()))
    np.random.default_rng(TR.SEED).shuffle(courses)
    fold_of = {c: i % args.folds for i, c in enumerate(courses)}
    fold = df["m_course_id"].map(fold_of).to_numpy()
    scores = np.zeros(len(df))
    for k in range(args.folds):
        train = fold != k
        model = xgb.XGBRanker(**{**TR.PARAMS, "n_estimators": trees})
        model.fit(X[train], df.loc[train, "label"], qid=df.loc[train, "qid"])
        scores[~train] = model.predict(X[~train])
        print(f"[xfit] fold {k + 1}/{args.folds}: trained on {int(train.sum())} rows, "
              f"scored {int((~train).sum())}", flush=True)
    out = HYBRID / "room_scores_xfit.csv"
    pd.DataFrame({"m_section_id": df["m_section_id"], "m_room_id": df["m_room_id"],
                  "score": scores}).to_csv(out, index=False)
    print(f"{len(df)} cross-fitted scores, {df['m_section_id'].nunique()} sections -> {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("traces", "labels", "train", "export", "xfit"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    args = parser.parse_args()
    {"traces": traces, "labels": labels, "train": train, "export": export, "xfit": xfit}[args.step](args)


if __name__ == "__main__":
    main()
