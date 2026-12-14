"""Can each cohort's students register their term's courses together? Read-only check of a schedule.

    .venv311\Scripts\python.exe scripts\study_plans\check_cohorts.py            # the manual schedule (fixtures)

For every fall cohort (programme + term) and every student stream, it asks whether AT LEAST ONE
combination of sections exists with no two of them clashing in real time:

  * cohort courses: the programme's plan term, or for a programme placed by year digit the whole year;
    a course not offered to that stream this term is skipped (the offering decides);
  * one option per course = one lecture section plus, when the course has labs or tutorials, one lab
    and one tutorial with the SAME section number (21 with 21L / 21X / 21T);
  * each elective group in the cohort needs one option of any of its courses that fits too;
  * streams (registrar campus codes): men = MAM + UOS, women = MAW + UOS, medical = MDM + UOS;
    a programme whose offered sections are mostly MDM is checked as medical, every other one for men
    and women; satellite campuses (FAM, KO*, KU*, DH*) are left out;
  * clashes use production's rule (constraints.slots_clash): same day and at least one shared minute;
    the TBA placeholder slot never clashes, a section with no time never clashes.

Reads `UOS programs studyplan/cohorts/` and the offline snapshot in tests/fixtures/ (schedule 1 is the
manual schedule). Writes `UOS programs studyplan/cohorts/check_<label>.csv` and prints a summary.
"""
import argparse
import collections
import csv
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from backend.models.models import Timeslot  # noqa: E402  (registers each slot's day/start/end)
from backend.Optimization.constraints import is_placeholder_timeslot, slots_clash  # noqa: E402

COHORTS = ROOT / "UOS programs studyplan" / "cohorts"
FIXTURES = ROOT / "tests" / "fixtures"
STREAMS = {"men": {"MAM", "UOS"}, "women": {"MAW", "UOS"}, "medical": {"MDM", "UOS"}}
ATTACHED = {"L": "lab", "X": "lab", "Y": "lab", "Z": "lab", "T": "tutorial"}
NODE_LIMIT = 300_000


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- the schedule as sections
def load_manual():
    """{(course_id, section): {"campus", "slots"}} from the fixtures (the manual schedule)."""
    timeslots = {}
    for t in json.loads((FIXTURES / "timeslots.json").read_text(encoding="utf-8")):
        ts = Timeslot(t)
        timeslots[ts.id] = ts
    campus = {}
    for r in json.loads((FIXTURES / "section_info.json").read_text(encoding="utf-8")):
        campus[(int(r["course_id"]), str(r["section"]).strip())] = r.get("campus")
    sections = {}
    for r in json.loads((FIXTURES / "schedule_1.json").read_text(encoding="utf-8")):
        key = (int(r["course_id"]), str(r["section"]).strip())
        s = sections.setdefault(key, {"campus": campus.get(key), "slots": set()})
        ts = timeslots.get(r.get("timeslot_id"))
        if ts is not None and not is_placeholder_timeslot(ts):
            s["slots"].add(ts.id)
    return sections


def split_section(no):
    """'21L' -> ('21', 'L'); '21' -> ('21', ''); '61EXN' -> ('61', 'EXN')."""
    m = re.match(r"^(\d+)\s*([A-Za-z]*)$", no)
    return (m.group(1), m.group(2).upper()) if m else (no, "")


def course_options(sections, stream):
    """{course_id: [frozenset of slot ids]} -- every way one student can take the course in `stream`:
    a lecture section plus one same-numbered lab and one same-numbered tutorial where those exist."""
    allowed = STREAMS[stream]
    by_course = collections.defaultdict(lambda: collections.defaultdict(lambda: {"main": [], "lab": [], "tutorial": []}))
    for (course, no), s in sections.items():
        if s["campus"] not in allowed:
            continue
        base, suffix = split_section(no)
        kind = ATTACHED.get(suffix[:1], "main") if len(suffix) == 1 else "main"
        by_course[course][base][kind].append(frozenset(s["slots"]))
    options = {}
    for course, bases in by_course.items():
        opts = []
        for base, parts in bases.items():
            mains = parts["main"] or [frozenset()]        # a lab-only number stands on its own
            labs = parts["lab"] or [frozenset()]
            tuts = parts["tutorial"] or [frozenset()]
            if not parts["main"] and not parts["lab"] and not parts["tutorial"]:
                continue
            for m in mains:
                for lab in labs:
                    for t in tuts:
                        opts.append(m | lab | t)
        options[course] = opts
    return options


# ---------------------------------------------------------------- clash search
def clash(a, b):
    return any(slots_clash(x, y) for x in a for y in b)


def self_clash(option):
    slots = list(option)
    return any(slots_clash(slots[i], slots[j]) for i in range(len(slots)) for j in range(i + 1, len(slots)))


def find_combination(items):
    """items: [(label, [option slot sets])]. Returns (status, chosen labels or the blocking item).
    status: "pass", "fail" or "unknown" (search budget used up)."""
    items = [(label, [o for o in opts if not self_clash(o)]) for label, opts in items]
    empty = [label for label, opts in items if not opts]
    if empty:
        return "fail", f"no clash-free section of {empty[0]}"
    items.sort(key=lambda it: len(it[1]))
    nodes, deepest = 0, (0, items[0][0])

    def search(i, chosen):
        nonlocal nodes, deepest
        if i == len(items):
            return True
        if i > deepest[0]:
            deepest = (i, items[i][0])
        for opt in items[i][1]:
            nodes += 1
            if nodes > NODE_LIMIT:
                raise TimeoutError
            if all(not clash(opt, c) for c in chosen):
                chosen.append(opt)
                if search(i + 1, chosen):
                    return True
                chosen.pop()
        return False

    try:
        ok = search(0, [])
    except TimeoutError:
        return "unknown", f"search stopped after {NODE_LIMIT:,} steps"
    return ("pass", "") if ok else ("fail", f"stuck at {deepest[1]} (after {deepest[0]} of {len(items)} fitted)")


def pairwise(items):
    """The weaker rule for cohorts whose terms are only guessed (year digit): every PAIR of items must
    have at least one pair of sections that do not clash. Returns (status, detail)."""
    items = [(label, [o for o in opts if not self_clash(o)]) for label, opts in items]
    empty = [label for label, opts in items if not opts]
    if empty:
        return "fail", f"no clash-free section of {empty[0]}"
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (a, oa), (b, ob) = items[i], items[j]
            if not any(not clash(x, y) for x in oa for y in ob):
                bad.append(f"{a}x{b}")
    return ("pass", "") if not bad else ("fail", f"{len(bad)} pair(s) never compatible: {', '.join(bad[:4])}")


# ---------------------------------------------------------------- cohorts
def fall_cohorts(rows):
    """{(program, year): {"courses": set, "groups": [group]}} for every fall term; a programme placed by
    year digit contributes its whole year."""
    out = collections.defaultdict(lambda: {"courses": set(), "groups": [], "source": ""})
    for r in rows:
        year = int(r["year"])
        by_year = r["source"].startswith("year digit")
        if not by_year and r["season"] != "fall":
            continue
        if r["season"] == "summer":
            continue
        c = out[(r["program"], year)]
        c["source"] = r["source"]
        if r["item"] == "course" and r["course_id"]:
            c["courses"].add(int(r["course_id"]))
        elif r["item"] == "elective":
            c["groups"].append(r["group"])
    return out


def program_streams(cohorts, sections):
    """medical when most of a programme's offered sections are MDM, else men and women."""
    campus_of = collections.defaultdict(collections.Counter)
    for (course, _), s in sections.items():
        campus_of[course][s["campus"]] += 1
    streams = {}
    for program in {p for p, _ in cohorts}:
        counts = collections.Counter()
        for (p, _), c in cohorts.items():
            if p == program:
                for course in c["courses"]:
                    counts.update(campus_of.get(course, {}))
        mdm = counts.get("MDM", 0)
        streams[program] = ["medical"] if counts and mdm * 2 > sum(counts.values()) else ["men", "women"]
    return streams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="manual_fall2025")
    args = parser.parse_args()

    sections = load_manual()
    groups = collections.defaultdict(set)
    for r in read_csv(COHORTS / "elective_groups.csv"):
        groups[r["group"]].add(int(r["course_id"]))
    cohorts = fall_cohorts(read_csv(COHORTS / "cohort_courses.csv"))
    streams = program_streams(cohorts, sections)
    options = {s: course_options(sections, s) for s in STREAMS}

    results = []
    for (program, year), c in sorted(cohorts.items()):
        for stream in streams[program]:
            opts = options[stream]
            offered = sorted(course for course in c["courses"] if opts.get(course))
            items = [(f"{course:07d}", opts[course]) for course in offered]
            skipped_groups = 0
            for g in c["groups"]:
                members = [m for m in groups.get(g, ()) if m not in c["courses"] and opts.get(m)]
                if not members:
                    skipped_groups += 1
                    continue
                items.append((g, [o for m in members for o in opts[m]]))
            # Plan terms are known -> the full guarantee (HARD). A year-digit cohort only guesses the
            # term -> the weaker pairwise rule, reported but not enforced.
            hard = c["source"] == "study plan"
            if not items:
                status, detail = "nothing offered", ""
            elif hard:
                status, detail = find_combination(items)
            else:
                status, detail = pairwise(items)
            results.append({"program": program, "year": year, "fall_term": 2 * year - 1, "stream": stream,
                            "source": c["source"],
                            "rule": "combination (hard)" if hard else "pairwise (report only)",
                            "cohort_courses": len(c["courses"]),
                            "offered_courses": len(offered), "elective_groups": len(c["groups"]) - skipped_groups,
                            "status": status, "detail": detail})

    out = COHORTS / f"check_{args.label}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    counts = collections.Counter(r["status"] for r in results)
    print(f"{len(results)} cohort checks ({len(cohorts)} cohorts):", dict(counts))
    for rule in sorted({r["rule"] for r in results}):
        sub = collections.Counter(r["status"] for r in results if r["rule"] == rule)
        print(f"  {rule:26s}", dict(sub))
    print("wrote", out)


if __name__ == "__main__":
    main()
