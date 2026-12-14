# UoS study plans and course lists

Source: the degree pages under https://www.sharjah.ac.ae/Academics/Degree (159 programmes:
64 undergraduate including 3 minors, 93 graduate, 2 higher diplomas), fetched 14 Dec 2026.

- **Top-level files**: collected by hand (65 files).
- **`downloaded_2026-12-14/`**: the 102 documents linked from the degree pages that were not already
  here (compared by file content, not name). Named `<programme page>__<original file name>`. Most
  are study plans; some are catalogues or flowcharts. Not yet checked one by one.
- **`scraped_from_website_2026-12-14/`**:
  - `programs.csv`: one row per programme (URL, number of linked documents, number of courses listed).
  - `program_courses.csv`: every course table on every page (programme, category heading, code,
    title, credits, prerequisites). 7,030 rows. Course codes are the same numbers as the database's
    `course_id`; compare them as integers, because the database drops the leading zero (`0202112` is
    `202112`).

What the website does **not** give: which term or year a course belongs to. The pages group courses
by category (university, college or programme requirements; mandatory or elective). Only the study-plan
documents lay courses out by term.

Programmes with no document on their page (course list scraped from the page instead): Applied
Physics, Arabic for Non-Native Speakers, French Language and Literature, Healthcare Management, the
three minors (AI, Cybersecurity, Data Analytics), Doctor of Pharmacy, Master of Applied Mathematics,
MA AI in Education, MA Criminology, MA Strategic Communication for Tourism, Master of Media
Entrepreneurship, MSc Medical Diagnostic Imaging, PhD Criminology, PhD Physiotherapy, PhD Pharmacy,
Professional Master in Sharia Supervision, and the Postgraduate Diploma in Ultrasound. Master of
Leadership in Higher Education has neither a document nor a course list on its page.

Minor in AI: its page lists 8 courses as prose; all 8 are labelled "Mandatory" in the CSV, but the
minor is 18 credit hours (6 courses), so some of them are electives.
