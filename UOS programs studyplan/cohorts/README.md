# Student cohorts (built 14 Dec 2026)

Built by `scripts/study_plans/build_cohorts.py`, checked by `scripts/study_plans/check_cohorts.py`.
Undergraduate programmes only so far.

| File | What |
| --- | --- |
| `cohort_courses.csv` | programme, year, season (fall/spring/summer), term, course or elective group, source, document, flags |
| `elective_groups.csv` | `UNIV_DOMAIN_G`, `UNIV_DOMAIN_H`, and `DEPT:<programme>` (department electives from the page and the document) |
| `programs.csv` | how each programme was built, and what a person should review |
| `check_manual_fall2025.csv` | the Fall 2025 manual schedule checked against every fall cohort and stream |

## Rules (the user's decisions)

- A cohort is **programme + term**. The rules are written for every term, and **the term's offering
  decides**: a course not offered (to that stream) this term is skipped.
- Courses are matched by **course id** (the database's), never by title. A plan code missing from the
  database is mapped to the one database course with the same title, and flagged.
- **Streams:** men = MAM + UOS sections, women = MAW + UOS, medical = MDM + UOS. A programme whose
  sections are mostly MDM is medical; every other programme is checked for men and women. Satellite
  campuses (FAM, KO*, KU*, DH*) are left out.
- One option per course = a lecture section plus a lab and a tutorial **with the same section number**.
- Electives count: each elective slot needs one section of any course in its group to fit, and two
  slots need two different courses. Only an elective named in a course-name cell is a slot. In the
  Arabic two-column plans the same word also appears in the course-type cell and the legend, and those
  are not counted (see the `notes` column of `programs.csv` for what was left out).
- **HARD:** cohorts whose term comes from a study plan must have **at least one clash-free combination**
  (clashes judged in real time).
- **Report only:** cohorts placed by year digit + prerequisites, where the term is only a guess. They use
  a weaker **pairwise** rule: every pair of same-year courses needs at least one compatible pair of
  sections. They move to HARD once their programme has a usable term plan.

## Result on the Fall 2025 manual schedule

| rule | pass | fail | nothing offered |
| --- | --- | --- | --- |
| combination (hard), 25 programmes from plans | 178 | 9 | 3 |
| pairwise (report only), 36 programmes by year digit | 152 | 75 | 12 |

The 9 hard failures are either real registrar clashes or data errors; each needs a person
(e.g. Mechanical year 2: `0406302` and `0408201` each have a single section, both TR 09:30-10:45).
40 programmes carry review notes in `programs.csv`.
