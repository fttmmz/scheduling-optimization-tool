"""Turn the cohort CSVs into the JSON the engine reads (constraints/cohorts.py).

    .venv311\Scripts\python.exe scripts\study_plans\export_cohorts.py [--season fall]

Reads `UOS programs studyplan/cohorts/` (build_cohorts.py) and writes `cohorts/cohort_set_<season>.json`:
  * plan-based cohorts of that season -> rule "combination" (HARD);
  * year-digit cohorts -> rule "pairwise" (report only), one per programme and year, the whole year;
  * each programme's streams: medical when most of its courses' sections in the base schedule are MDM,
    otherwise men and women (needs tests/fixtures/ for the campus codes).
Writes nothing to the database; upload with scripts/study_plans/upload_cohorts.py.
"""
import argparse
import collections
import csv
import datetime
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
COHORTS = ROOT / "UOS programs studyplan" / "cohorts"
FIXTURES = ROOT / "tests" / "fixtures"
STREAMS = {"men": ["MAM", "UOS"], "women": ["MAW", "UOS"], "medical": ["MDM", "UOS"]}


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def campus_counts():
    """{course_id: Counter(campus)} from the base schedule's section_info."""
    out = collections.defaultdict(collections.Counter)
    for r in json.loads((FIXTURES / "section_info.json").read_text(encoding="utf-8")):
        out[int(r["course_id"])][r.get("campus")] += 1
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", default="fall", choices=["fall", "spring"])
    args = parser.parse_args()

    rows = read_csv(COHORTS / "cohort_courses.csv")
    groups = collections.defaultdict(list)
    for r in read_csv(COHORTS / "elective_groups.csv"):
        groups[r["group"]].append(int(r["course_id"]))

    cohorts = collections.OrderedDict()
    for r in rows:
        plan = r["source"] == "study plan"
        if r["season"] == "summer" or (plan and r["season"] != args.season):
            continue
        key = (r["program"], int(r["year"]))
        c = cohorts.setdefault(key, {"program": r["program"], "year": int(r["year"]),
                                     "term": int(r["term"]) if plan and r["term"] else None,
                                     "rule": "combination" if plan else "pairwise",
                                     "courses": set(), "groups": []})
        if r["item"] == "course" and r["course_id"]:
            c["courses"].add(int(r["course_id"]))
        elif r["item"] == "elective" and r["group"]:
            c["groups"].append(r["group"])

    campus = campus_counts()
    by_program = collections.defaultdict(collections.Counter)
    for (program, _), c in cohorts.items():
        for course in c["courses"]:
            by_program[program].update(campus.get(course, {}))
    out_cohorts = []
    for (program, _), c in cohorts.items():
        counts = by_program[program]
        medical = counts and counts.get("MDM", 0) * 2 > sum(counts.values())
        c["streams"] = ["medical"] if medical else ["men", "women"]
        c["courses"] = sorted(c["courses"])
        out_cohorts.append(c)

    used = {g for c in out_cohorts for g in c["groups"]}
    data = {
        "built_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "season": args.season,
        "streams": STREAMS,
        "groups": {g: sorted(set(groups[g])) for g in sorted(used)},
        "cohorts": out_cohorts,
    }
    out = COHORTS / f"cohort_set_{args.season}.json"
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    rules = collections.Counter(c["rule"] for c in out_cohorts)
    print(f"{len(out_cohorts)} cohorts ({dict(rules)}), {len(used)} elective groups -> {out}")


if __name__ == "__main__":
    main()
