"""Shared helpers for the RL scheduler experiments (ml/rl/).

load_data() reads the OFFLINE snapshot in tests/fixtures/ (gitignored), exactly
as build_ranking_dataset.load_data() on origin/main does, minus the manual
placements, which the RL work does not use. Kept here so these scripts run on
a branch that does not carry the other ml/ scripts.
"""
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ml"))

from backend.models.models import (  # noqa: E402
    Room, Timeslot, build_sections, section_info_index,
)
from backend.Optimization import constraints as C  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
# Redirectable, so a re-run on another build (ml/registrar_env.py) leaves the earlier episodes and models alone.
DATA_DIR = pathlib.Path(os.environ.get("RL_DATA_DIR", ROOT / "ml" / "data" / "rl"))
MODEL_DIR = pathlib.Path(os.environ.get("RL_MODEL_DIR", ROOT / "ml" / "models" / "rl"))

MODES = ("xgb", "noxgb")


def _read(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def load_data():
    """Sections, rooms and real timeslots, built the way the loader builds them.

    With REGISTRAR_PRACTICE=1 in the environment the registrar practice is learned and active first
    (ml/registrar_env.py), so candidates and features are those of the final build.
    """
    import registrar_env
    registrar_env.activate_if_requested()
    rows = _read("schedule_1.json")
    rooms = [Room(r) for r in _read("rooms.json")]
    info = (section_info_index(_read("section_info.json"))
            if (FIXTURES / "section_info.json").exists() else {})
    # Same filter as loader.load_timeslots(): drop the TBA bucket and the
    # zero-duration placeholders.
    timeslots = [
        ts for ts in (Timeslot(t) for t in _read("timeslots.json"))
        if not C.is_placeholder_timeslot(ts)
    ]
    return build_sections(rows, info), rooms, timeslots


def parse_seeds(text):
    """'1-5' -> [1..5]; '1,3,9' -> [1, 3, 9]; '1-3,10' also works."""
    seeds = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            seeds.extend(range(int(lo), int(hi) + 1))
        elif part:
            seeds.append(int(part))
    return seeds
