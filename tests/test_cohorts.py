"""Student cohorts: a programme's term courses must be registrable together (constraints/cohorts.py).

Each test pins one of the rules decided on 14 Dec 2026: at least one clash-free combination; the
offering decides; streams by campus code; a lab must match its lecture's number; electives need one
fitting section; year-digit cohorts are reported, never counted; nothing changes while inactive.
"""
import pytest

from backend.models.models import ScheduleItem, Timeslot
from backend.Optimization.constraints import activate_cohorts
from backend.Optimization.constraints.cohorts import CohortSet, cohort_report, count_cohort_conflicts
from backend.Optimization.evaluation import count_hard_conflicts

# Ids far from the other test modules' fixtures: the slot registry is shared.
MW_0930 = Timeslot({"timeslot_id": 9101, "day": "MW", "start_time": "09:30:00", "end_time": "10:45:00"})
M_0930 = Timeslot({"timeslot_id": 9102, "day": "M", "start_time": "09:30:00", "end_time": "10:45:00"})
TR_0930 = Timeslot({"timeslot_id": 9103, "day": "TR", "start_time": "09:30:00", "end_time": "10:45:00"})
MW_1045 = Timeslot({"timeslot_id": 9104, "day": "MW", "start_time": "10:45:00", "end_time": "12:00:00"})
TR_1100 = Timeslot({"timeslot_id": 9105, "day": "TR", "start_time": "11:00:00", "end_time": "12:15:00"})
R_0800 = Timeslot({"timeslot_id": 9106, "day": "R", "start_time": "08:00:00", "end_time": "09:15:00"})
W_0800 = Timeslot({"timeslot_id": 9107, "day": "W", "start_time": "08:00:00", "end_time": "09:15:00"})
W_0930 = Timeslot({"timeslot_id": 9108, "day": "W", "start_time": "09:30:00", "end_time": "10:45:00"})

A, B, C, D = 1500101, 1500102, 1500103, 1500104


def item(course, section, slot, campus="UOS"):
    return ScheduleItem(course, "", "Lecture Undergraduate", 1, 30, None, None,
                        slot.id if slot else None, section, campus=campus)


def cohorts(courses, groups=(), rule="combination", streams=("men", "women"), group_members=None):
    return CohortSet({
        "season": "fall",
        "groups": group_members or {},
        "cohorts": [{"program": "P", "year": 1, "term": 1, "rule": rule, "streams": list(streams),
                     "courses": list(courses), "groups": list(groups)}],
    })


@pytest.fixture(autouse=True)
def nothing_active():
    activate_cohorts(None)
    yield
    activate_cohorts(None)


def test_one_clash_free_combination_is_enough():
    # A has two sections; one of them clashes with B, the other does not.
    schedule = [item(A, "1", MW_0930), item(A, "2", TR_0930), item(B, "1", M_0930)]
    assert count_cohort_conflicts(schedule, cohorts([A, B])) == 0


def test_no_combination_is_one_hard_conflict_per_stream():
    schedule = [item(A, "1", MW_0930), item(B, "1", M_0930)]       # Monday 09:30 overlaps
    assert count_cohort_conflicts(schedule, cohorts([A, B])) == 2   # men and women


def test_touching_ends_do_not_clash():
    schedule = [item(A, "1", MW_0930), item(B, "1", MW_1045)]       # 10:45 end, 10:45 start
    assert count_cohort_conflicts(schedule, cohorts([A, B])) == 0


def test_a_course_not_offered_this_term_is_skipped():
    schedule = [item(A, "1", MW_0930)]                              # B has no sections at all
    assert count_cohort_conflicts(schedule, cohorts([A, B])) == 0


def test_an_unplaced_section_is_not_an_option():
    schedule = [item(A, "1", MW_0930), item(B, "1", M_0930), item(B, "2", None)]
    assert count_cohort_conflicts(schedule, cohorts([A, B])) == 2


def test_streams_only_use_their_own_campus_sections():
    # B's clash-free section is women-only: women pass, men fail.
    schedule = [item(A, "1", MW_0930), item(B, "1", M_0930, "MAM"), item(B, "51", TR_0930, "MAW")]
    assert count_cohort_conflicts(schedule, cohorts([A, B])) == 1


def test_satellite_sections_belong_to_no_stream():
    schedule = [item(A, "1", MW_0930), item(B, "1", M_0930), item(B, "71", TR_0930, "KOM")]
    assert count_cohort_conflicts(schedule, cohorts([A, B])) == 2


def test_a_lab_must_match_its_lecture_number():
    # B meets Monday 09:30. Lecture 1 is free but its lab 1L clashes; lecture 2 clashes but its lab
    # 2L is free. Only "lecture 1 + lab 2L" would fit, and mixing numbers is not allowed.
    schedule = [item(A, "1", TR_0930), item(A, "1L", MW_0930),
                item(A, "2", MW_0930), item(A, "2L", TR_1100),
                item(B, "1", M_0930)]
    assert count_cohort_conflicts(schedule, cohorts([A, B])) == 2
    schedule.append(item(A, "3", TR_1100))                          # a lecture with no lab
    assert count_cohort_conflicts(schedule, cohorts([A, B])) == 0


def test_an_elective_group_needs_one_section_that_fits():
    members = {"G": [C, D]}
    clash = [item(A, "1", MW_0930), item(C, "1", M_0930)]
    assert count_cohort_conflicts(clash, cohorts([A], ["G"], group_members=members)) == 2
    fits = clash + [item(D, "1", TR_0930)]
    assert count_cohort_conflicts(fits, cohorts([A], ["G"], group_members=members)) == 0


def test_two_elective_slots_need_two_different_courses():
    # Two slots from group G = {C, D}. C's two sections fit together, but one course cannot fill both
    # slots; D's section 1 meets MW and TR 09:30, so it clashes with both. Fails until D has a free one.
    members = {"G": [C, D]}
    schedule = [item(C, "1", MW_0930), item(C, "2", TR_0930), item(D, "1", MW_0930), item(D, "1", TR_0930)]
    assert count_cohort_conflicts(schedule, cohorts([], ["G", "G"], group_members=members)) == 2
    schedule.append(item(D, "2", TR_1100))
    assert count_cohort_conflicts(schedule, cohorts([], ["G", "G"], group_members=members)) == 0


def test_pairwise_cohorts_are_reported_not_counted():
    schedule = [item(A, "1", MW_0930), item(B, "1", M_0930)]
    cs = cohorts([A, B], rule="pairwise")
    assert count_cohort_conflicts(schedule, cs) == 0
    report = cohort_report(schedule, cs)
    assert report["hard_failed"] == [] and len(report["pairwise_failed"]) == 2


def _repair(schedule, valid):
    """finalize_schedule's cohort pass with a hand-made valid-slot cache {(course, section): ids}."""
    from backend.Optimization.constraints.repair import repair_student_cohorts
    slots = [MW_0930, M_0930, TR_0930, MW_1045, TR_1100, R_0800, W_0800, W_0930]
    return repair_student_cohorts(schedule, [], slots, valid_timeslot_cache=valid)


def test_repair_moves_a_section_to_give_the_cohort_a_combination():
    a, b = item(A, "1", MW_0930), item(B, "1", M_0930)
    activate_cohorts(cohorts([A, B]))
    _repair([a, b], {(A, "1"): {MW_0930.id, TR_0930.id}, (B, "1"): {M_0930.id}})
    assert a.timeslot_id == TR_0930.id
    assert count_cohort_conflicts([a, b]) == 0


def test_repair_fixes_a_cohort_that_needs_two_moves():
    # Two separate clashes (A-B on Monday 09:30, C-D on Tuesday 09:30): no single move fixes the
    # cohort, so the repair has to keep the first move as progress.
    a, b = item(A, "1", MW_0930), item(B, "1", M_0930)
    c, d = item(C, "1", TR_0930), item(D, "1", TR_0930)
    activate_cohorts(cohorts([A, B, C, D]))
    valid = {(A, "1"): {MW_0930.id, MW_1045.id}, (B, "1"): {M_0930.id},
             (C, "1"): {TR_0930.id, TR_1100.id}, (D, "1"): {TR_0930.id}}
    _repair([a, b, c, d], valid)
    assert count_cohort_conflicts([a, b, c, d]) == 0
    assert (a.timeslot_id, c.timeslot_id) == (MW_1045.id, TR_1100.id)


def test_repair_fixes_two_three_way_conflicts_with_no_incompatible_pair():
    # Law year 3, women, 14 Dec: every PAIR of courses has a compatible pair of sections, but no full
    # combination exists. X needs Y or Z out of its way, and so does P with Q or R. Fixing one triangle
    # leaves the cohort failing; it still has to count as progress.
    X, Y, Z, P, Q, R = 1500111, 1500112, 1500113, 1500114, 1500115, 1500116
    x1, x2, y, z = item(X, "1", M_0930), item(X, "2", TR_0930), item(Y, "1", MW_0930), item(Z, "1", TR_0930)
    p1, p2, q, r = item(P, "1", MW_1045), item(P, "2", TR_1100), item(Q, "1", MW_1045), item(R, "1", TR_1100)
    schedule = [x1, x2, y, z, p1, p2, q, r]
    activate_cohorts(cohorts([X, Y, Z, P, Q, R]))
    assert count_cohort_conflicts(schedule) == 2
    valid = {(X, "1"): {M_0930.id}, (X, "2"): {TR_0930.id}, (Y, "1"): {MW_0930.id},
             (Z, "1"): {TR_0930.id, R_0800.id}, (P, "1"): {MW_1045.id}, (P, "2"): {TR_1100.id},
             (Q, "1"): {MW_1045.id}, (R, "1"): {TR_1100.id, W_0800.id}}
    _repair(schedule, valid)
    assert count_cohort_conflicts(schedule) == 0
    assert (z.timeslot_id, r.timeslot_id) == (R_0800.id, W_0800.id)


def test_repair_makes_two_moves_together_when_neither_helps_alone():
    # Law year 3, women, 14 Dec (seed 3): X (MW 09:30, nowhere else to go) clashes with Y on Monday and
    # with Z on Wednesday. Moving Y alone or Z alone still leaves X out, so only a two-move plan works.
    X, Y, Z = 1500121, 1500122, 1500123
    x, y, z = item(X, "1", MW_0930), item(Y, "1", M_0930), item(Z, "1", W_0930)
    schedule = [x, y, z]
    activate_cohorts(cohorts([X, Y, Z]))
    assert count_cohort_conflicts(schedule) == 2
    _repair(schedule, {(X, "1"): {MW_0930.id}, (Y, "1"): {M_0930.id, TR_0930.id},
                       (Z, "1"): {W_0930.id, TR_1100.id}})
    assert count_cohort_conflicts(schedule) == 0
    assert (x.timeslot_id, y.timeslot_id, z.timeslot_id) == (MW_0930.id, TR_0930.id, TR_1100.id)


def test_repair_never_takes_a_busy_room_or_teacher():
    a, b = item(A, "1", MW_0930), item(B, "1", M_0930)
    a.room_id = 7
    other = item(C, "1", TR_0930)              # room 7 is busy at the only other slot A may use
    other.room_id = 7
    activate_cohorts(cohorts([A, B]))
    _repair([a, b, other], {(A, "1"): {MW_0930.id, TR_0930.id}, (B, "1"): {M_0930.id}})
    assert (a.timeslot_id, a.room_id) == (MW_0930.id, 7)       # stays put: nothing free
    assert count_hard_conflicts([a, b, other]) == 2            # the cohort still fails (men, women)

    teacher = item(D, "1", TR_0930)
    teacher.instructor_ids = (42,)
    a2, b2 = item(A, "1", MW_0930), item(B, "1", M_0930)
    a2.instructor_ids = (42,)                  # A's teacher already teaches at TR 09:30
    _repair([a2, b2, teacher], {(A, "1"): {MW_0930.id, TR_0930.id}, (B, "1"): {M_0930.id}})
    assert a2.timeslot_id == MW_0930.id


def test_repair_does_nothing_while_cohorts_are_inactive():
    a, b = item(A, "1", MW_0930), item(B, "1", M_0930)
    _repair([a, b], {(A, "1"): {MW_0930.id, TR_0930.id}, (B, "1"): {M_0930.id}})
    assert a.timeslot_id == MW_0930.id


def test_hard_tier_counts_cohorts_only_while_active():
    schedule = [item(A, "1", MW_0930), item(B, "1", M_0930)]
    assert count_hard_conflicts(schedule) == 0
    activate_cohorts(cohorts([A, B], streams=("men",)))
    assert count_hard_conflicts(schedule) == 1
