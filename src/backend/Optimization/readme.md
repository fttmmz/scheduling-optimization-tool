This folder contains the optimization engine.

- `engine.py`: `ALGORITHM_REGISTRY` and `SchedulingEngine`, the entry point the API calls
- `Algorithims/`: one module per algorithm (see `ALGORITHM_GUIDE.md` at the repo root)
- `constraints/`: the rules (module map in `constraints/__init__.py`)
- `evaluation.py`: hard/unscheduled/soft tiers, conflict counts and fitness
- `InstructorPreferences/`: optional instructor-preference penalty and refinement
- `schedule_fairness.py`: per-instructor fairness measures for a schedule
- `benchmark_seeds.py`: the shared seed list (do not edit)
