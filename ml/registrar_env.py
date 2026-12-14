"""Make the ml/ pipelines run on the FINAL BUILD: the registrar practice learned and active.

Ranker traces, candidate files and RL episodes built without it describe rooms and slots the algorithms
are no longer offered. Anything that builds candidates or runs an algorithm for training must call activate() first, in
every process that does so (multiprocessing workers included).

    from registrar_env import activate
    activate()          # learns the practice from tests/fixtures (the offline copy of the base schedule)

The practice learned here is identical to the one scripts/data_import/build_registrar_practice.py stores
from the live database (checked byte for byte when the two were first built).

Output folders are redirected by environment variables, so the previous data and models stay untouched:

    REGISTRAR_PRACTICE=1       ml/rl/common.load_data() calls activate()
    ML_DATA_DIR=<dir>          ml_greedy / rl_scheduler read <dir>/hybrid/room_scores.csv  (already supported)
    RL_DATA_DIR, RL_MODEL_DIR  ml/rl episode and model folders (ml/rl/common.py)
"""
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from backend.models.models import (  # noqa: E402
    Room, Section, Timeslot, build_sections, group_rows_by_pattern, instructors_in, section_info_index,
)
from backend.Optimization import constraints as C  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"


def _read(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def activate():
    """Learn the practice from the offline snapshot and make it the active one. Returns it."""
    C.activate_registrar_practice(None)         # learn() must run on the generic model
    rows = _read("schedule_1.json")
    rooms = [Room(r) for r in _read("rooms.json")]
    info = (section_info_index(_read("section_info.json"))
            if (FIXTURES / "section_info.json").exists() else {})
    timeslots = [ts for ts in (Timeslot(t) for t in _read("timeslots.json"))
                 if not C.is_placeholder_timeslot(ts)]
    sections, slots, room_ids = [], [], []
    for section_key, patterns in group_rows_by_pattern(rows).items():
        for pattern_index, (key, pattern_rows) in enumerate(patterns.items()):
            sections.append(Section(pattern_rows[0], instructor_ids=instructors_in(pattern_rows),
                                    pattern_index=pattern_index, pattern_count=len(patterns),
                                    info=info.get(section_key)))
            room_ids.append(key[0])
            slots.append(key[1])
    assert [s.id for s in sections] == [s.id for s in build_sections(rows, info)]
    practice = C.RegistrarPractice(C.learn_registrar_practice(sections, timeslots, rooms, slots, room_ids))
    C.activate_registrar_practice(practice)
    return practice


def activate_if_requested():
    if os.environ.get("REGISTRAR_PRACTICE"):
        return activate()
    return None
