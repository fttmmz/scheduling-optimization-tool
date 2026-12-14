"""Post-passes every algorithm runs on its result (via finalize_schedule).

They fix sibling meeting blocks and, while student cohorts are active, cohorts whose courses cannot be
registered together -- couplings no algorithm tracks while placing."""

from collections import Counter

from .classification import group_siblings, instructor_occupancy_ids, sibling_key
from .overlap import OverlapSet, slots_clash
from .rooms import get_viable_rooms_for_schedule_item
from .timeslots import get_valid_timeslots_for_section

# Both passes judge "free" in real time (overlap.py): a room or teacher is busy at every slot that overlaps
# one it holds, and two blocks of a section clash when their slots overlap, not only when the IDs match.
# Judged by slot ID, these passes moved blocks into rooms busy at overlapping hours and left a section's
# blocks on R 08:00-11:59 and R 08:00-12:00 -- every clash left in the overlap-aware runs came from here.


def _clashes_taken(slot, taken):
    return any(slots_clash(slot, other) for other in taken)


def _occupancy_of(schedule):
    rooms = OverlapSet()
    instructors = OverlapSet()
    for item in schedule:
        if item.timeslot_id is None:
            continue
        if item.room_id is not None:
            rooms.add((item.room_id, item.timeslot_id))
        for instructor_id in instructor_occupancy_ids(item):
            instructors.add((instructor_id, item.timeslot_id))
    return rooms, instructors


def resolve_sibling_time_conflicts(schedule, sections, timeslots,
                                   valid_timeslot_cache=None):
    """Give each meeting block of one section its own hour.

    The five algorithms place blocks independently and have no cross-block
    state, so a section that meets twice happily gets both blocks at the same
    time -- which is impossible for the students, and which nothing else in the
    model catches: the blocks may carry no room and no instructor.

    Threading a coupling constraint through five different placement loops for
    the eleven sections this affects would be disproportionate, so it is
    repaired here instead. A block only moves to a slot that is valid for its
    course type and free for its room and every one of its instructors, so this
    can never introduce a conflict; blocks with nowhere to go are left alone and
    still register in count_sibling_conflicts().
    """
    groups = group_siblings(schedule)
    if not groups:
        return schedule

    if valid_timeslot_cache is None:
        # Only the handful of sections that actually have siblings, rather than
        # rebuilding the whole cache.
        valid_timeslot_cache = {
            sibling_key(section): {
                ts.id for ts in get_valid_timeslots_for_section(section, timeslots)
            }
            for section in sections
            if sibling_key(section) in groups
        }

    occupied_rooms, occupied_instructors = _occupancy_of(schedule)

    for key, group in groups.items():
        candidates = sorted(valid_timeslot_cache.get(key) or ())
        taken = set()

        for item in group:
            current = item.timeslot_id
            if current is None:
                continue
            if not _clashes_taken(current, taken):
                taken.add(current)
                continue

            instructors = instructor_occupancy_ids(item)
            # The block's own booking must not make an overlapping candidate look busy.
            if item.room_id is not None:
                occupied_rooms.discard((item.room_id, current))
            for instructor_id in instructors:
                occupied_instructors.discard((instructor_id, current))
            replacement = next(
                (
                    slot for slot in candidates
                    if not _clashes_taken(slot, taken)
                    and (item.room_id is None
                         or (item.room_id, slot) not in occupied_rooms)
                    and all((instructor_id, slot) not in occupied_instructors
                            for instructor_id in instructors)
                ),
                None,
            )
            new = current if replacement is None else replacement

            if item.room_id is not None:
                occupied_rooms.add((item.room_id, new))
            for instructor_id in instructors:
                occupied_instructors.add((instructor_id, new))

            item.timeslot_id = new
            taken.add(new)

    return schedule


def finalize_schedule(schedule, sections, timeslots, valid_timeslot_cache=None,
                      rooms=None):
    """Repairs every algorithm applies to the schedule it returns.

    Order matters: separate the sibling blocks in TIME first, because two blocks
    sharing an hour can never also share a room -- unifying rooms before the
    times are fixed would silently do nothing. The student-cohort repair moves
    blocks in time too, so it also runs before the rooms are unified.
    """
    schedule = resolve_sibling_time_conflicts(
        schedule, sections, timeslots, valid_timeslot_cache
    )
    schedule = repair_student_cohorts(schedule, sections, timeslots, valid_timeslot_cache, rooms)
    return unify_sibling_rooms(schedule, rooms)


def repair_student_cohorts(schedule, sections, timeslots, valid_timeslot_cache=None, rooms=None,
                           max_passes=6):
    """Move sections so failing student cohorts get a clash-free combination back (cohorts.py).

    Only while cohorts are active; otherwise the schedule is returned untouched. For every cohort and
    stream with no clash-free combination, each placed block of each of its courses is tried in its own
    valid timeslots, preferred hours first. A move is taken only when
      * the block's room (or, for a single-block section, another allowed room) is free at the new slot,
        every one of its instructors is free, and its sibling blocks do not clash with it -- so the move
        never adds a room, instructor or sibling conflict; and
      * it fixes the cohort and the number of failing cohorts that contain the moved course goes DOWN
        (cohorts without that course cannot change); or, for a cohort that needs several moves, one
        more of the cohort's courses fits alongside the others (cohorts.max_satisfiable) without
        raising that number.
    Passes repeat (up to *max_passes*) so a cohort with two clashes is fixed one move at a time.
    Soft costs may rise: a hard conflict (3.0) outweighs any soft cost. Unplaced sections stay unplaced.
    """
    from . import cohorts as C
    from .timeslots import time_soft_penalty

    cohort_set = C.active()
    if cohort_set is None or not cohort_set.hard:
        return schedule

    ts_by_id = {ts.id: ts for ts in timeslots}
    section_by_key = {(s.course.id, str(s.no), getattr(s, "pattern_index", 0)): s for s in sections}
    by_course = {}
    for item in schedule:
        by_course.setdefault(int(item.course_id), []).append(item)
    # Cohorts each course belongs to (as a course or inside an elective group).
    touches = {}
    for cohort in cohort_set.hard:
        for course in cohort.courses.union(*cohort.groups):
            touches.setdefault(course, []).append(cohort)
    clash = C._Clash()

    def failing(cohorts):
        bad = set()
        needed = {c for cohort in cohorts for c in cohort.courses.union(*cohort.groups)}
        items = [it for c in needed for it in by_course.get(c, ())]
        for stream in {s for cohort in cohorts for s in cohort.streams}:
            options = C.section_options(items, cohort_set.streams.get(stream, frozenset()))
            for cohort in cohorts:
                if stream in cohort.streams:
                    its = C._items(cohort, options, clash)
                    if its and not C.has_combination(its, clash):
                        bad.add((id(cohort), stream))
        return bad

    def candidate_slots(item):
        key = (item.course_id, str(item.section))
        ids = (valid_timeslot_cache or {}).get(key)
        if ids is None:
            section = section_by_key.get((item.course_id, str(item.section), item.pattern_index))
            ids = {ts.id for ts in get_valid_timeslots_for_section(section, timeslots)} if section else set()
        return sorted((i for i in ids if i in ts_by_id and i != item.timeslot_id),
                      key=lambda i: (time_soft_penalty(item, ts_by_id[i]), i))

    def cohort_items(cohort, stream):
        items = [it for c in cohort.courses.union(*cohort.groups) for it in by_course.get(c, ())]
        return C._items(cohort, C.section_options(items, cohort_set.streams.get(stream, frozenset())), clash)

    def still_fails(cohort, stream):
        """One cohort in one stream: the cheap first test for a candidate move."""
        its = cohort_items(cohort, stream)
        return bool(its) and not C.has_combination(its, clash)

    def unmet(cohort, stream):
        """Progress measure for a cohort that needs several moves: how many of its courses cannot be
        held alongside the others (0 = the cohort passes). Counting incompatible PAIRS missed cohorts
        with two separate three-way conflicts: they have none, so fixing one looked like no progress."""
        its = cohort_items(cohort, stream)
        return len(its) - C.max_satisfiable(its, clash)

    occupied_rooms, occupied_instructors = _occupancy_of(schedule)
    siblings = group_siblings(schedule)
    viable_rooms = {}

    def book(item, add):
        if item.timeslot_id is None:
            return
        op = occupied_rooms.add if add else occupied_rooms.discard
        if item.room_id is not None and item.timeslot_id is not None:
            op((item.room_id, item.timeslot_id))
        op = occupied_instructors.add if add else occupied_instructors.discard
        for i in instructor_occupancy_ids(item):
            op((i, item.timeslot_id))

    def free_placement(item, slot):
        """(slot, room) when *item* can sit at *slot* without a room, instructor or sibling clash, given
        the current bookings (its own booking must already be removed); otherwise None."""
        if any((i, slot) in occupied_instructors for i in instructor_occupancy_ids(item)):
            return None
        group = [s for s in siblings.get(sibling_key(item), ()) if s is not item]
        if any(s.timeslot_id is not None and slots_clash(slot, s.timeslot_id) for s in group):
            return None
        room = item.room_id
        if room is not None and (room, slot) in occupied_rooms:
            room = None
            if not group and rooms:
                if id(item) not in viable_rooms:
                    viable_rooms[id(item)] = [r.id for r in get_viable_rooms_for_schedule_item(item, rooms)]
                room = next((r for r in viable_rooms[id(item)] if (r, slot) not in occupied_rooms), None)
            if room is None:
                return None
        return slot, room

    def plan_moves(cohort, stream, budget=2, max_plans=40):
        """Two coordinated moves for a cohort that no single move helps (Law year 3, women, 14 Dec: a
        lab clashes with one course and a lecture with another; moving either alone changes nothing).
        Searches section combinations where up to *budget* blocks of the cohort's own courses go to free
        slots, then applies a plan only if it fixes the cohort without more failing cohorts overall."""
        allowed = cohort_set.streams.get(stream, frozenset())

        def free_slots(item):
            book(item, False)
            out = [p for p in (free_placement(item, s) for s in candidate_slots(item)) if p]
            book(item, True)
            return out

        plans = C.move_plans(cohort, [it for c in cohort.courses for it in by_course.get(c, ())],
                             [it for g in cohort.groups for c in g for it in by_course.get(c, ())],
                             allowed, free_slots, clash, budget=budget)
        for n, moves in enumerate(plans):
            if n >= max_plans:
                break
            moved_courses = {int(it.course_id) for it, _ in moves}
            affected = list({id(c): c for course in moved_courses for c in touches.get(course, ())}.values())
            before = failing(affected)
            old = [(it, it.timeslot_id, it.room_id) for it, _ in moves]
            applied = []
            for it, _ in moves:
                book(it, False)
            for it, (slot, _) in moves:
                placement = free_placement(it, slot)     # re-checked: the moved blocks may share a room
                if placement is None:
                    break
                it.timeslot_id, it.room_id = placement
                book(it, True)
                applied.append(it)
            ok = len(applied) == len(moves) and not still_fails(cohort, stream)
            if ok and len(failing(affected)) < len(before):
                return True
            for it in applied:
                book(it, False)
            for it, slot, room in old:
                it.timeslot_id, it.room_id = slot, room
                book(it, True)
        return False

    for _ in range(max_passes):
        bad_pairs = C.failed_cohorts(schedule, cohort_set)
        if not bad_pairs:
            break
        moved_any = False
        for cohort, stream in bad_pairs:
            allowed = cohort_set.streams.get(stream, frozenset())
            # Courses shared by fewer cohorts first: moving them is cheaper to check and less likely
            # to break another programme (Arabic Language sits in 20 programmes' plans).
            courses = sorted(cohort.courses.union(*cohort.groups),
                             key=lambda c: (len(touches.get(c, ())), c))
            if not still_fails(cohort, stream):
                continue                        # an earlier move already fixed this cohort
            unmet_before = unmet(cohort, stream)
            fixed = False
            for course in courses:
                affected = touches.get(course, [])
                before = None                   # computed only once a candidate fixes the target
                for item in by_course.get(course, ()):
                    if item.timeslot_id is None or item.campus not in allowed:
                        continue
                    old_slot, old_room = item.timeslot_id, item.room_id
                    instructors = instructor_occupancy_ids(item)
                    group = [s for s in siblings.get(sibling_key(item), ()) if s is not item]
                    if old_room is not None:
                        occupied_rooms.discard((old_room, old_slot))
                    for i in instructors:
                        occupied_instructors.discard((i, old_slot))
                    accepted, viable = False, None
                    for slot in candidate_slots(item):
                        if any((i, slot) in occupied_instructors for i in instructors):
                            continue
                        if any(s.timeslot_id is not None and slots_clash(slot, s.timeslot_id) for s in group):
                            continue
                        room = old_room
                        if old_room is not None and (old_room, slot) in occupied_rooms:
                            room = None
                            if not group and rooms:
                                if viable is None:
                                    viable = [r.id for r in get_viable_rooms_for_schedule_item(item, rooms)]
                                room = next((r for r in viable if (r, slot) not in occupied_rooms), None)
                            if room is None:
                                continue
                        item.timeslot_id, item.room_id = slot, room
                        solved = not still_fails(cohort, stream)
                        # A move counts when it fixes the cohort, or -- for a cohort that needs several
                        # moves -- when one more of its courses fits alongside the others.
                        progress = solved or unmet(cohort, stream) < unmet_before
                        if progress:
                            if before is None:
                                item.timeslot_id, item.room_id = old_slot, old_room
                                before = failing(affected)
                                item.timeslot_id, item.room_id = slot, room
                            after = len(failing(affected))
                            # Fixing must lower the failing count; a partial step must not raise it.
                            if after < len(before) or (not solved and after <= len(before)):
                                accepted = True
                                break
                        item.timeslot_id, item.room_id = old_slot, old_room
                    if item.room_id is not None:
                        occupied_rooms.add((item.room_id, item.timeslot_id))
                    for i in instructors:
                        occupied_instructors.add((i, item.timeslot_id))
                    if accepted:
                        moved_any = fixed = True
                        break
                if fixed:
                    break
            if not fixed and still_fails(cohort, stream):
                fixed = plan_moves(cohort, stream)
                moved_any = moved_any or fixed
        if not moved_any:
            break
    return schedule


def unify_sibling_rooms(schedule, rooms=None):
    """Move every meeting block of one section into a single shared room.

    A section that meets twice a week meets in the SAME place both times; the
    source data does exactly that. The algorithms place each block independently
    and have no cross-block state, so rather than thread a coupling constraint
    through five different placement loops, this repairs it afterwards -- the
    affected population is six sections, so a repair pass is the proportionate
    tool.

    Pass *rooms* to search the section's whole ranked room list, not only the
    rooms its blocks already happen to sit in. Without it the repair gives up
    whenever those two or three rooms are busy at one of the hours, even though
    some other perfectly good room is free at all of them -- which left one
    section split in roughly 3% of runs. With it, a section stays split only when
    NO room it could use is free across all of its meeting hours.

    Rooms already in use by the group are tried FIRST, so a schedule that is
    already unified is never churned, and the wider list is ranked by soft
    penalty so the fallback prefers rooms that suit the section anyway.

    Never creates a conflict: a block only moves if the target room is actually
    free at that block's timeslot. Blocks that cannot move are left where they
    are, so this can improve the schedule but never break it. Mutates in place
    and returns the schedule.
    """
    occupied = OverlapSet(
        (item.room_id, item.timeslot_id)
        for item in schedule
        if item.room_id is not None and item.timeslot_id is not None
    )

    for group in group_siblings(schedule).values():
        roomed = [item for item in group
                  if item.room_id is not None and item.timeslot_id is not None]
        if len(roomed) < 2:
            continue
        if len({item.room_id for item in roomed}) == 1:
            continue  # already unified

        # Free the group's own bookings first, so a room is not judged busy on
        # account of the very blocks being moved.
        for item in roomed:
            occupied.discard((item.room_id, item.timeslot_id))

        # Try the rooms these blocks already sit in -- all are viable for this
        # section by construction. Most-used first, ties on lowest id so repeated
        # runs converge rather than oscillate. Trying every candidate rather than
        # only the most common one matters: the popular room is often busy at one
        # sibling's hour while a less popular one is free at all of them.
        counts = Counter(item.room_id for item in roomed)
        candidates = sorted(counts, key=lambda room_id: (-counts[room_id], room_id))

        # Then every other room this section could use, best-fit first. Ranked
        # over the FULL room list rather than the default top-25, because this
        # is a last resort: a slightly worse room shared by both blocks beats a
        # good room used by only one.
        if rooms:
            seen = set(candidates)
            for room in get_viable_rooms_for_schedule_item(
                roomed[0], rooms, limit=len(rooms)
            ):
                if room.id not in seen:
                    seen.add(room.id)
                    candidates.append(room.id)

        target = next(
            (
                room_id for room_id in candidates
                if all((room_id, item.timeslot_id) not in occupied
                       for item in roomed)
            ),
            None,
        )

        if target is not None:
            for item in roomed:
                item.room_id = target

        for item in roomed:
            occupied.add((item.room_id, item.timeslot_id))

    return schedule
