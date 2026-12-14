"""Student cohorts: the courses a programme's students take in one term must be registrable together.

A cohort is (programme, term). For the term being scheduled, a cohort is satisfied when AT LEAST ONE
combination of sections exists, one per course, with no two of them clashing in real time:

  * a course not offered to that stream in this schedule is skipped (the offering decides);
  * one option per course = a lecture section plus, if the course has them, a lab (L/X/Y/Z) and a
    tutorial (T) with the SAME section number (21 + 21L + 21T);
  * an elective group in the cohort needs one option of any of its courses to fit as well; two elective
    slots (or a slot and a mandatory course) are never filled by the same course;
  * a cohort is checked once per student stream: men = MAM + UOS sections, women = MAW + UOS,
    medical = MDM + UOS (registrar campus codes); satellite campuses are not part of any stream;
  * a section with no time (unscheduled) is not an option; clashes use slots_clash.

Two rules (decided 14 Dec 2026):
  "combination"  cohorts whose term comes from a study plan: HARD, counted by count_cohort_conflicts();
  "pairwise"     cohorts placed by year digit only: REPORTED by cohort_report(), never in the fitness.
                 Every pair of their courses needs one compatible pair of sections.

Data: built by scripts/study_plans/build_cohorts.py, exported to JSON by
scripts/study_plans/export_cohorts.py, stored in the Supabase table `student_cohorts` and loaded by
database/loader.py. While nothing is active every function here returns 0 / empty, so tests, scripts
and the API behave exactly as before. The JSON:

    {"built_at": "...", "season": "fall",
     "streams": {"men": ["MAM", "UOS"], ...},
     "groups": {"UNIV_DOMAIN_G": [course ids], ...},
     "cohorts": [{"program": "Computer-Science", "year": 3, "term": 5, "rule": "combination",
                  "streams": ["men", "women"], "courses": [1501330, ...], "groups": ["UNIV_DOMAIN_G"]}]}
"""
import re
from collections import defaultdict

from .overlap import slots_clash

DEFAULT_STREAMS = {"men": ("MAM", "UOS"), "women": ("MAW", "UOS"), "medical": ("MDM", "UOS")}
ATTACHED = {"L": "lab", "X": "lab", "Y": "lab", "Z": "lab", "T": "tutorial"}
SEARCH_LIMIT = 200_000          # steps per cohort before the search gives up (counted as satisfied)


class Cohort:
    __slots__ = ("program", "year", "term", "rule", "streams", "courses", "groups")

    def __init__(self, data, groups):
        self.program = data["program"]
        self.year = int(data["year"])
        self.term = data.get("term")
        self.rule = data.get("rule", "combination")
        self.streams = tuple(data.get("streams") or ("men", "women"))
        self.courses = frozenset(int(c) for c in data.get("courses", ()))
        # Each group: the courses that can fill the slot, minus the cohort's own mandatory courses.
        self.groups = tuple(frozenset(int(c) for c in groups.get(g, ())) - self.courses
                            for g in data.get("groups", ()))

    def label(self):
        return f"{self.program} year {self.year}"


class CohortSet:
    """The cohorts that apply to the term being scheduled."""

    def __init__(self, data):
        self.built_at = data.get("built_at")
        self.season = data.get("season", "fall")
        self.streams = {k: frozenset(v) for k, v in (data.get("streams") or DEFAULT_STREAMS).items()}
        groups = data.get("groups", {})
        self.cohorts = [Cohort(c, groups) for c in data.get("cohorts", ())]

    @property
    def hard(self):
        return [c for c in self.cohorts if c.rule == "combination"]

    @property
    def reported(self):
        return [c for c in self.cohorts if c.rule == "pairwise"]


_ACTIVE = [None]


def active():
    """The loaded CohortSet, or None."""
    return _ACTIVE[0]


def activate(cohort_set):
    """Make *cohort_set* (a CohortSet, its JSON dict, or None) the one the evaluator uses."""
    if isinstance(cohort_set, dict):
        cohort_set = CohortSet(cohort_set)
    _ACTIVE[0] = cohort_set


# ---------------------------------------------------------------- the schedule as options
def _split(section_no):
    m = re.match(r"^\s*(\d+)\s*([A-Za-z]*)\s*$", str(section_no))
    return (m.group(1), m.group(2).upper()) if m else (str(section_no), "")


def section_options(schedule, campuses):
    """{course_id: [frozenset of timeslot ids]}: every way one student in a stream (`campuses`) can take
    each course in *schedule*. Unplaced sections are not options."""
    slots = defaultdict(set)
    campus_of = {}
    for item in schedule:
        if item.timeslot_id is None:
            continue
        key = (int(item.course_id), str(item.section))
        slots[key].add(item.timeslot_id)
        campus_of[key] = item.campus
    parts = defaultdict(lambda: defaultdict(lambda: {"main": [], "lab": [], "tutorial": []}))
    for (course, no), ids in slots.items():
        if campus_of[(course, no)] not in campuses:
            continue
        base, suffix = _split(no)
        kind = ATTACHED.get(suffix, "main") if len(suffix) == 1 else "main"
        parts[course][base][kind].append(frozenset(ids))
    options = {}
    for course, bases in parts.items():
        opts = []
        for p in bases.values():
            for m in p["main"] or [frozenset()]:
                for lab in p["lab"] or [frozenset()]:
                    for tut in p["tutorial"] or [frozenset()]:
                        opts.append(m | lab | tut)
        options[course] = opts
    return options


class _Clash:
    """slots_clash between two options, memoised per pair of slot ids."""

    def __init__(self):
        self.memo = {}

    def pair(self, a, b):
        key = (a, b) if a <= b else (b, a)
        hit = self.memo.get(key)
        if hit is None:
            hit = self.memo[key] = slots_clash(a, b)
        return hit

    def options(self, x, y):
        return any(self.pair(a, b) for a in x for b in y)

    def inside(self, x):
        s = list(x)
        return any(self.pair(s[i], s[j]) for i in range(len(s)) for j in range(i + 1, len(s)))


def _items(cohort, options, clash):
    """[(label, [(course, clash-free option)])] for the cohort's offered courses and its elective groups.
    Each option carries its course, so two elective slots are never filled by the same course."""
    items = [(c, [(c, o) for o in options[c]]) for c in sorted(cohort.courses) if options.get(c)]
    for g in cohort.groups:
        pool = [(c, o) for c in sorted(g) if options.get(c) for o in options[c]]
        if pool:
            items.append(("group", pool))
    return [(label, [o for o in opts if not clash.inside(o[1])]) for label, opts in items]


def _compatible(x, y, clash):
    """Two (course, slots) choices a student can hold together: different courses, no clash."""
    return x[0] != y[0] and not clash.options(x[1], y[1])


def has_combination(items, clash, limit=SEARCH_LIMIT):
    """True when one option per item can be chosen with no two clashing and no course taken twice
    (depth-first, fewest options first). A search that runs past *limit* steps is treated as satisfied:
    never a false hard conflict."""
    if any(not opts for _, opts in items):
        return False
    order = sorted(items, key=lambda it: len(it[1]))
    steps = [0]

    def search(i, chosen):
        if i == len(order):
            return True
        for opt in order[i][1]:
            steps[0] += 1
            if steps[0] > limit:
                raise TimeoutError
            if all(_compatible(opt, c, clash) for c in chosen):
                chosen.append(opt)
                if search(i + 1, chosen):
                    return True
                chosen.pop()
        return False

    try:
        return search(0, [])
    except TimeoutError:
        return True


def max_satisfiable(items, clash, limit=SEARCH_LIMIT):
    """The largest number of *items* a student can hold at once (one compatible option each, the rest
    left out). Equals len(items) exactly when has_combination() is True. The repair's progress measure:
    a cohort with two separate three-way conflicts has no incompatible PAIR, yet a move that fixes one of
    them raises this number. Branch and bound; past *limit* steps the best found so far is returned."""
    order = sorted(items, key=lambda it: len(it[1]))
    best, steps = [0], [0]

    def search(i, chosen):
        if len(chosen) + len(order) - i <= best[0]:
            return
        if i == len(order):
            best[0] = len(chosen)
            return
        for opt in order[i][1]:
            steps[0] += 1
            if steps[0] > limit:
                raise TimeoutError
            if all(_compatible(opt, c, clash) for c in chosen):
                chosen.append(opt)
                search(i + 1, chosen)
                chosen.pop()
                if best[0] == len(order):
                    return
        search(i + 1, chosen)                   # leave item i out

    try:
        search(0, [])
    except TimeoutError:
        pass
    return best[0]


def _section_combos(items, campuses):
    """{course: [tuple of the items one student attends]}: section_options, but keeping the items (every
    meeting block of the lecture, its same-numbered lab and tutorial) so blocks can be moved."""
    blocks = defaultdict(list)
    for item in items:
        if item.timeslot_id is not None and item.campus in campuses:
            blocks[(int(item.course_id), str(item.section))].append(item)
    parts = defaultdict(lambda: defaultdict(lambda: {"main": [], "lab": [], "tutorial": []}))
    for (course, no), its in blocks.items():
        base, suffix = _split(no)
        kind = ATTACHED.get(suffix, "main") if len(suffix) == 1 else "main"
        parts[course][base][kind].append(its)
    combos = defaultdict(list)
    for course, bases in parts.items():
        for p in bases.values():
            for m in p["main"] or [[]]:
                for lab in p["lab"] or [[]]:
                    for tut in p["tutorial"] or [[]]:
                        combos[course].append(tuple(m) + tuple(lab) + tuple(tut))
    return combos


def move_plans(cohort, course_items, group_items, campuses, free_slots, clash, budget=2,
               limit=SEARCH_LIMIT):
    """Yield [(item, (slot, room))] plans: at most *budget* blocks of the cohort's own courses moved to
    a free placement (free_slots(item) -> [(slot, room)], judged against the current bookings), after
    which the cohort has a clash-free combination. Plans with fewer moves come first per course;
    elective sections are never moved (a group has many sections to choose from). The caller re-checks
    each plan as a whole, since two moved blocks may compete for one room or teacher."""
    memo = {}

    def free(item):
        if id(item) not in memo:
            memo[id(item)] = free_slots(item)
        return memo[id(item)]

    items = []
    for course, combos in sorted(_section_combos(course_items, campuses).items()):
        if course not in cohort.courses:
            continue
        opts = []
        for combo in combos:
            slots = frozenset(it.timeslot_id for it in combo)
            opts.append((course, slots, ()))
            for b in combo:
                rest = frozenset(it.timeslot_id for it in combo if it is not b)
                for slot, room in free(b):
                    opts.append((course, rest | {slot}, ((b, (slot, room)),)))
        items.append(opts)
    group_combos = _section_combos(group_items, campuses)
    for g in cohort.groups:
        pool = [(c, frozenset(it.timeslot_id for it in combo), ())
                for c in sorted(g) for combo in group_combos.get(c, ())]
        if pool:
            items.append(pool)
    items = [[o for o in opts if not clash.inside(o[1])] for opts in items]
    if any(not opts for opts in items):
        return
    order = sorted(items, key=len)
    for opts in order:
        opts.sort(key=lambda o: len(o[2]))
    steps = [0]

    def search(i, chosen, moves):
        if i == len(order):
            yield list(moves)
            return
        for opt in order[i]:
            if len(moves) + len(opt[2]) > budget:
                continue
            steps[0] += 1
            if steps[0] > limit:
                return
            if all(opt[0] != c[0] and not clash.options(opt[1], c[1]) for c in chosen):
                chosen.append(opt)
                yield from search(i + 1, chosen, moves + list(opt[2]))
                chosen.pop()

    yield from search(0, [], [])


def pairwise_ok(items, clash):
    """[(a, b)] pairs of items that have no compatible pair of options."""
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if not any(_compatible(x, y, clash) for x in items[i][1] for y in items[j][1]):
                bad.append((items[i][0], items[j][0]))
    return bad


# ---------------------------------------------------------------- what the evaluator calls
def _per_stream(schedule, cohort_set):
    cache, clash = {}, _Clash()

    def options(stream):
        if stream not in cache:
            cache[stream] = section_options(schedule, cohort_set.streams.get(stream, frozenset()))
        return cache[stream]

    return options, clash


def failed_cohorts(schedule, cohort_set=None):
    """[(cohort, stream)] of HARD cohorts with no clash-free combination in *schedule*."""
    cohort_set = cohort_set or active()
    if cohort_set is None:
        return []
    options, clash = _per_stream(schedule, cohort_set)
    failed = []
    for cohort in cohort_set.hard:
        for stream in cohort.streams:
            items = _items(cohort, options(stream), clash)
            if items and not has_combination(items, clash):
                failed.append((cohort, stream))
    return failed


def count_cohort_conflicts(schedule, cohort_set=None):
    """HARD tier: cohort-streams whose students cannot register their term's courses together.
    0 when no cohorts are active."""
    return len(failed_cohorts(schedule, cohort_set))


def cohort_report(schedule, cohort_set=None):
    """For display: the failing hard cohorts and the pairwise (report-only) problems."""
    cohort_set = cohort_set or active()
    if cohort_set is None:
        return {"active": False}
    options, clash = _per_stream(schedule, cohort_set)
    hard = [{"cohort": c.label(), "stream": s} for c, s in failed_cohorts(schedule, cohort_set)]
    pairwise = []
    for cohort in cohort_set.reported:
        for stream in cohort.streams:
            bad = pairwise_ok(_items(cohort, options(stream), clash), clash)
            if bad:
                pairwise.append({"cohort": cohort.label(), "stream": stream, "pairs": len(bad),
                                 "example": [str(x) for x in bad[0]]})
    return {"active": True, "built_at": cohort_set.built_at, "season": cohort_set.season,
            "hard_cohorts": len(cohort_set.hard), "hard_failed": hard,
            "reported_cohorts": len(cohort_set.reported), "pairwise_failed": pairwise}
