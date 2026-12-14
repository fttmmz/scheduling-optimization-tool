"""Experiment-only Q-model helpers for ml/rl/iterate.py, kept out of the production rl_scheduler.py.

The production module loads a model only through load_policy(), which falls back to the static ranker
when anything is missing. Data collection with a behaviour model must not fall back -- it would log the
static ranker's episodes under the model's name -- so it uses load_q_model() here, which fails instead.
"""
import json
from pathlib import Path

from common import load_data  # noqa: F401  (puts src/ on sys.path)

from backend.Optimization.Algorithims import rl_scheduler as RL  # noqa: E402


def epsilon_q_policy(model, epsilon):
    """Behaviour policy for a later round of data collection: the Q model's choice with probability
    1 - epsilon, otherwise a uniformly random one of the TOP_K. Exploration is around the learned
    policy, not around the static ranker as in RL.epsilon_policy."""
    choose = RL.q_policy(model)

    def policy(X, rng):
        if rng.random() < epsilon:
            return int(rng.integers(len(X)))
        return choose(X, rng)
    return policy


def load_q_model(model):
    """(TreeEnsemble, spec) for a model name in RL_MODEL_DIR or a path, checked against this code."""
    path = Path(model)
    if not path.suffix:
        path = RL._model_dir() / f"{model}.json"
    spec_path = path.with_name(path.stem + ".spec.json")
    if not path.exists() or not spec_path.exists():
        raise FileNotFoundError(f"RL model not found ({path})")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec["features"] != RL.feature_names(spec["mode"]):
        raise ValueError(f"{spec_path}: feature list does not match this code")
    ensemble = RL.TreeEnsemble(path)
    if ensemble.n_features != len(spec["features"]):
        raise ValueError(f"{path}: model has {ensemble.n_features} features, spec lists "
                         f"{len(spec['features'])}")
    return ensemble, spec
