# ml/: the learned parts of the scheduler

Two algorithms in the API use offline-trained models. Neither needs xgboost or sklearn at run time:

- **`ml_greedy`** reads a room-score table, `hybrid/room_scores.csv` in `$ML_DATA_DIR`. An XGBoost
  learning-to-rank model, trained on hybrid's finished schedules, wrote it once.
- **`rl`** reads a fitted-Q-iteration model, `rl_q.json` + `rl_q.spec.json` in `$RL_MODEL_DIR`,
  and evaluates it with numpy. It also reads the room-score table.

If a file is missing, both fall back with a printed warning (`ml_greedy` to GRASP's formula, `rl` to
`ml_greedy`), so the API always runs. The results are then worse and do not match `REPRODUCING.md`.
Method, results and references for `rl`: `RL_SCHEDULER_METHODS.md`.

Training dependencies (not deployed): `pip install -r ml/requirements.txt`.

## What is kept here (14 Dec 2026)

| Path | What | In git |
| --- | --- | --- |
| `data_registrar/hybrid/room_scores.csv` | **the current room-score table** (fingerprint `72cb020e43ac46b5`) | no |
| `data_registrar/hybrid/room_scores_xfit.csv` | the same, cross-fitted (`ML_GREEDY_SCORES=hybrid_xfit`) | no |
| `models_registrar/*.json` | the trained rankers behind that table, and `training_report.json` | no |
| `models_registrar/rl/fqiet_xgb_et280.*` | **the current RL model** (fingerprint `768d423abd8a0f7b`); deployed renamed as `rl_q.*` | no |
| `data/render_secrets_registrar/` | the files uploaded as Render secrets: `rl_q.json`, `rl_q.spec.json`, `room_scores.b64` (+ `.csv.gz`). Matches the two above | no |
| `data/azure_secrets/` | the same model, table and an `institution_data.py`, laid out for another host; used by `scripts/run_demo_local.ps1` | no |
| `data/render_secrets/`, `data/render_secrets_upload/` | older secret bundles (pre-registrar model, and a 18 Nov upload with a different `rl_q.json`). Kept until it is confirmed which one Render serves | no |
| `*.py`, `rl/*.py` | the pipelines below | partly |

Everything else (traces, candidate CSVs, 1,700+ RL episodes, ~800 experiment models, benchmark logs,
the pre-registrar ranker and table) was moved to `D:\uniDB\archive-2026-12-14\ml\`. All of it can be
regenerated with the scripts below.

## Running locally with the current models

```
$env:ML_DATA_DIR  = "<repo>\ml\data_registrar"
$env:RL_MODEL_DIR = "<repo>\ml\data\azure_secrets\rl"     # holds rl_q.json / rl_q.spec.json
```

Or use `scripts/run_demo_local.ps1`, which sets both.

## Retraining (needs `tests/fixtures/`)

The models must be trained on the **final build**, with the registrar practice active.
`registrar_env.py` learns that practice from the fixtures and activates it in every process.

**Room ranker → room-score table** (`retrain_registrar.py` runs the whole chain and writes to
`data_registrar/` and `models_registrar/`):

```
python ml/retrain_registrar.py traces --workers 8   # collect_hybrid_traces.py: hybrid on seeds 1-30
python ml/retrain_registrar.py labels               # build_ranking_dataset.py + build_trace_labels.py
python ml/retrain_registrar.py train                # train_ranker.py (XGBoost rank:ndcg)
python ml/retrain_registrar.py export               # export_room_scores.py -> room_scores.csv
python ml/retrain_registrar.py xfit                 # cross-fitted table
```

**RL model** (`ml/rl/`):

| Script | Role |
| --- | --- |
| `common.py` | loads the fixtures; `RL_DATA_DIR` / `RL_MODEL_DIR` choose the output folders |
| `collect_episodes.py` | logs epsilon-greedy construction episodes around the static ranker |
| `fqi_extratrees.py` | **trains the deployed model**: FQI with frozen totally-randomised trees, run to convergence |
| `train_q.py` | the XGBoost FQI / Monte-Carlo trainer the extra-trees trainer builds on |
| `q_tools.py` | `load_q_model`, `epsilon_q_policy` (used by collection and tests) |
| `benchmark.py` | one JSON line per (model, seed) |

The exact commands are in `RL_SCHEDULER_METHODS.md` §9.

**Whenever the base schedule, rooms or slots change**, rebuild the `registrar_practice` row first.
Then retrain both models, update the Render secret files, and update the fingerprints in
`scripts/check_setup.py` and `REPRODUCING.md`.
