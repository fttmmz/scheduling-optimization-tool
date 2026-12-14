"""Build the student cohorts: which courses each programme's students take in each term.

    .venv311\Scripts\python.exe scripts\study_plans\build_cohorts.py

A cohort is (programme, term). Rules (decided 14 Dec 2026, see HANDOVER.md §6):
  * the term comes from the programme's study plan; the newest version that parses cleanly is used;
  * without a usable plan: the programme's page course list, placed by the year digit (the digit after
    the 4-digit department prefix: 1501[3]30 -> year 3) and the prerequisite chain (a course whose
    prerequisite has the same year digit goes in that year's spring term, otherwise the fall term);
  * courses are matched by course id only; a plan code missing from the database is mapped to the one
    database course with the same title, if there is exactly one, and flagged for review;
  * elective slots become groups ("at least one section of the group must fit"): University electives
    are Domain G (Humanities and Arts) and Domain H (Natural and Health Sciences); a department elective
    slot is the programme's elective list from its page; a free elective constrains nothing.
Every term is written (fall = odd terms, spring = even, summer separate); the base schedule is a fall
term, so only odd terms can be tested against it for now.

Reads only: the files under `UOS programs studyplan/` and the `courses` table (read-only, for ids,
titles and credits). Writes `UOS programs studyplan/cohorts/`:
  cohort_courses.csv   program, year, season, term, item, course_id / group, source, document, flags
  elective_groups.csv  group, course_id
  programs.csv         one row per programme: how its cohorts were built and whether to review them
Undergraduate programmes only for now; minors are listed but have no terms.
"""
import collections
import csv
import json
import pathlib
import re
import subprocess
import sys
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parents[2]
FOLDER = ROOT / "UOS programs studyplan"
SCRAPED = FOLDER / "scraped_from_website_2026-12-14"
OUT = FOLDER / "cohorts"

UNIVERSITY_COMPULSORY = {104100, 201102, 202112, 204102, 302200, 1501100}
DOMAIN_G = {103103, 103104, 104130, 201140, 202130, 203100, 203102, 203200, 204103, 206102, 206103,
            302150, 308131, 308150, 601109, 602246, 700100, 800107, 800108, 900107, 1602100}
DOMAIN_H = {401142, 406102, 503101, 505100, 505101, 507101, 1430101, 1450100}

MIN_TERMS, MIN_CODES_PER_TERM, MAX_CODES_PER_TERM = 6, 2, 9
MIN_CREDITS, MAX_CREDITS = 9, 21
MAX_YEAR_COURSES = 14  # two terms of ~7: more than this in one year of a year-digit list is suspect
MAX_ODD_TERMS = 2   # a plan with this many implausible terms is still used, flagged for review
WINDOW = 30         # a code more than this many lines below the last term/year label is not in the plan grid


# ---------------------------------------------------------------- inputs
def db_courses():
    """{course_id: (name, credits)} from the courses table, read-only."""
    from dotenv import dotenv_values
    from supabase import create_client
    from supabase.lib.client_options import SyncClientOptions
    env = dotenv_values(ROOT / "src" / "backend" / ".env")
    client = create_client(env["NEXT_PUBLIC_SUPABASE_URL"],
                           env.get("SUPABASE_SERVER_KEY") or env["NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY"],
                           options=SyncClientOptions(auto_refresh_token=False, persist_session=False))
    rows, start = [], 0
    while True:
        page = client.table("courses").select("course_id,name,credits").range(start, start + 999).execute().data
        rows += page
        if len(page) < 1000:
            break
        start += 1000
    return {int(r["course_id"]): (r["name"], r["credits"]) for r in rows}


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def title_map():
    """{missing plan code: database code} where exactly one database course has the same title."""
    out = {}
    for r in read_csv(SCRAPED / "missing_matched_by_title.csv"):
        cands = r["database_same_title"].split()
        if len(cands) == 1:
            out[int(r["code"])] = int(cands[0])
    return out


# ---------------------------------------------------------------- text
# Bidi controls and the tatweel, stripped from Arabic text (built from code points so the source
# file itself holds no invisible characters).
BIDI = dict.fromkeys([0x200E, 0x200F, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
                      0x2066, 0x2067, 0x2068, 0x2069, 0x0640], None)
ARABIC_FOLD = str.maketrans({"ی": "ي", "ى": "ي", "ک": "ك", "أ": "ا", "إ": "ا", "آ": "ا", "ھ": "ه", "ۀ": "ه"})


def normalize(raw):
    """(normalized line, index map normalized->raw). NFKC undoes Arabic presentation forms; a
    character that expands (the lam-alef ligature) maps every piece back to the same raw index."""
    chars, index = [], []
    for i, ch in enumerate(raw):
        n = unicodedata.normalize("NFKC", ch).translate(BIDI).translate(ARABIC_FOLD).lower()
        for c in n:
            chars.append(c)
            index.append(i)
    return "".join(chars), index


def document_text(path):
    if path.suffix.lower() == ".pdf":
        r = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"], capture_output=True)
        return r.stdout.decode("utf-8", errors="replace")
    return ""          # .doc / .docx: not parsed yet -> the programme falls back


# ---------------------------------------------------------------- term labels
ORD_EN = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
          "eighth": 8, "ninth": 9, "tenth": 10, "forth": 4}
ORD_AR = {"الاول": 1, "الاولي": 1, "الثاني": 2, "الثانية": 2, "الثالث": 3, "الثالثة": 3, "الرابع": 4,
          "الرابعة": 4, "الخامس": 5, "الخامسة": 5, "السادس": 6, "السادسة": 6, "السابع": 7, "الثامن": 8,
          "التاسع": 9, "العاشر": 10}
NUM = r"([1-9]|1[0-2])"
EN_ORD = "|".join(ORD_EN)
AR_ORD = "|".join(sorted(ORD_AR, key=len, reverse=True))
YEAR_PATTERNS = [
    re.compile(rf"\b({EN_ORD})\s+(?:year|level)\b"),
    re.compile(r"\b([1-6])(?:st|nd|rd|th)\s+(?:year|level)\b"),
    re.compile(r"\byear\s*([1-6])\b"),
    re.compile(rf"(?:السنة|المستوي)\s*({AR_ORD})"),
]
TERM_PATTERNS = [
    re.compile(rf"\b{NUM}(?:st|nd|rd|th)\s+(?:term|semester)\b"),
    re.compile(rf"\b({EN_ORD})\s+(?:term|semester)\b"),
    re.compile(rf"\b(?:term|semester)\s*{NUM}\b"),
    re.compile(rf"الفصل\s*(?:الدراسي\s*)?({AR_ORD})"),
]
SEASON_PATTERNS = [
    (re.compile(r"\bfall\b(?!\s*[-/]?\s*\d{4})"), "fall"),
    (re.compile(r"\bspring\b(?!\s*[-/]?\s*\d{4})"), "spring"),
    (re.compile(r"\bsummer\b"), "summer"),
    (re.compile(r"الخريف"), "fall"),
    (re.compile(r"الربيع"), "spring"),
    (re.compile(r"الصيفي"), "summer"),
]
CODE = re.compile(r"(?<![\dxX])(\d{7})(?![\dxX])")
CHR_ROW = re.compile(r"^\s*\d{1,2}\s*chr\b")
# "Elec 1", "Elect.", "Elective(s)" -- whole words, so "Electrical" / "Electronic" never match.
ELECTIVE = re.compile(r"\belec(?:t(?:ive)?s?)?(?=\W|\d|$)|اختياري|اختياريه")
UNIV_WORD = re.compile(r"univ|جامعة|جامعه")
FREE_WORD = re.compile(r"free|general|حر")
# Arabic two-column plans write "اختياري" three times for ONE slot: in the course name ("تخصص اختياري",
# "متطلب جامعة اختياري"), in the course-type cell ("ت. اختياري", often wrapped onto the next line) and
# in the legend ("ت. اختياري: متطلب تخصص اختياري"). A match is a SURE slot only in the name cell: it
# carries one of these words just before it and has no ":" next to it. Plan validation still counts every
# match (so the same document is chosen as before); only sure slots become cohort constraints, because an
# elective counted twice makes a cohort that no timetable can satisfy (Early-Childhood year 4 had 8).
AR_SLOT_WORD = re.compile(r"تخصص|جامعة|جامعه|كلية|كليه|قسم|حر|متطلب|مساق|مقرر")


def elective_matches(norm):
    """[(match, sure)] for the ELECTIVE words in a line (see AR_SLOT_WORD)."""
    out = []
    for m in ELECTIVE.finditer(norm):
        if m.group(0).startswith("elec"):
            out.append((m, True))
            continue
        before, after = norm[max(0, m.start() - 15):m.start()], norm[m.end():m.end() + 3]
        legend = ":" in before or ":" in after
        out.append((m, not legend and bool(AR_SLOT_WORD.search(norm[max(0, m.start() - 12):m.start()]))))
    return out


def ordinal(text):
    t = text.strip()
    if t.isdigit():
        return int(t)
    return ORD_EN.get(t) or ORD_AR.get(t)


def tokens(norm, index):
    """Year, term and season labels on one line: [(raw position, kind, value)]."""
    found = []
    for p in YEAR_PATTERNS:
        for m in p.finditer(norm):
            found.append((index[m.start()], "year", ordinal(m.group(1))))
    for p in TERM_PATTERNS:
        for m in p.finditer(norm):
            found.append((index[m.start()], "ord", ordinal(m.group(1))))
    covered = [(index[m.start()], index[m.end() - 1]) for p in TERM_PATTERNS for m in p.finditer(norm)]
    for p, season in SEASON_PATTERNS:
        for m in p.finditer(norm):
            pos = index[m.start()]
            if not any(a <= pos <= b for a, b in covered):
                found.append((pos, "season", season))
    found.sort()
    # one label per position (e.g. "third year" also reads as nothing else)
    out, last = [], None
    for t in found:
        if last is None or t[0] != last:
            out.append(t)
        last = t[0]
    return out


def resolve(kind, value, year):
    """A term label -> (year, season). Ordinals above 2, or with no year in context, are absolute."""
    if kind == "season":
        return (year, value) if year else None
    if kind == "ord":
        if value and value <= 2 and year:
            return (year, "fall" if value == 1 else "spring")
        if value:
            return ((value + 1) // 2, "fall" if value % 2 else "spring")
    return None


def nearest(columns, pos):
    """The column whose label starts nearest to `pos` (layout text keeps visual positions, so this
    works for right-to-left plans too)."""
    return min(columns, key=lambda c: abs(c[0] - pos))[1]


# ---------------------------------------------------------------- one document
def parse_plan(text):
    """{(year, season): [codes]} and {(year, season): [elective kinds]} for the FIRST plan in a document."""
    lines = text.splitlines()
    if sum(bool(CHR_ROW.match(normalize(l)[0])) for l in lines) >= 4:
        return parse_chr_rows(lines)
    placed, electives = collections.defaultdict(list), collections.defaultdict(list)
    year_cols, term_cols, block_year, block_term = [], [], None, None
    last_label, done = -10 ** 6, set()
    for n, raw in enumerate(lines):
        norm, index = normalize(raw)
        toks = tokens(norm, index)
        years = [t for t in toks if t[1] == "year"]
        terms = [t for t in toks if t[1] != "year"]
        if len(years) >= 2:
            year_cols, block_year, last_label = [(p, v) for p, _, v in years], None, n
        elif len(years) == 1:
            block_year, year_cols, term_cols, block_term, last_label = years[0][2], [], [], None, n
        if len(terms) >= 2:
            cols = []
            # "1st term ... 8th term" on one line: every label is absolute, even 1 and 2.
            absolute = any(kind == "ord" and (value or 0) > 2 for _, kind, value in terms)
            for p, kind, value in terms:
                y = None if absolute else (nearest(year_cols, p) if year_cols else block_year)
                r = resolve(kind, value, y)
                if r:
                    cols.append((p, r))
            if cols:
                labels = {r for _, r in cols}
                if len(done) >= MIN_TERMS and len(labels & done) * 2 >= len(labels):
                    break                       # a second plan version starts: keep the first
                term_cols, block_term, last_label = cols, None, n
        elif len(terms) == 1:
            p, kind, value = terms[0]
            y = nearest(year_cols, p) if year_cols else block_year
            r = resolve(kind, value, y)
            if r:
                if r in done and len(done) >= MIN_TERMS:
                    break
                block_term, term_cols, last_label = r, [], n
        if n - last_label > WINDOW:
            continue
        codes = [(index[m.start()], int(m.group(1))) for m in CODE.finditer(norm)]
        if term_cols:
            for pos, code in codes:
                placed[nearest(term_cols, pos)].append(code)
                done.add(nearest(term_cols, pos))
            for m, sure in elective_matches(norm):
                electives[nearest(term_cols, index[m.start()])].append((elective_kind(norm, m.start()), sure))
        elif block_term:
            if codes:                           # one course per line: later codes are prerequisites
                placed[block_term].append(codes[0][1])
                done.add(block_term)
            found = elective_matches(norm)
            if found and not codes:
                m, sure = found[0]
                electives[block_term].append((elective_kind(norm, m.start()), sure))
    return earliest_only(placed), electives


def earliest_only(placed):
    """A course belongs to the earliest term it is listed in; a later mention is a prerequisite."""
    order = sorted(placed, key=lambda t: (t[0], {"fall": 0, "spring": 1, "summer": 2}[t[1]]))
    seen, out = set(), collections.defaultdict(list)
    for t in order:
        for c in placed[t]:
            if c not in seen:
                seen.add(c)
                out[t].append(c)
    return out


def parse_chr_rows(lines):
    """Flowcharts with one row per term, each starting 'NN CHr' (Computer/Electrical Engineering).
    Rows are terms in order; a code goes to the nearest row label above or below it."""
    rows = [n for n, l in enumerate(lines) if CHR_ROW.match(normalize(l)[0])]
    placed, electives = collections.defaultdict(list), collections.defaultdict(list)
    order = [((i // 2) + 1, "fall" if i % 2 == 0 else "spring") for i in range(len(rows))]
    for n, raw in enumerate(lines):
        norm, index = normalize(raw)
        if n < rows[0] - 2 or n > rows[-1] + 3:
            continue
        row = min(range(len(rows)), key=lambda i: (abs(rows[i] - n), rows[i] > n))
        term = order[row]
        for m in CODE.finditer(norm):
            placed[term].append(int(m.group(1)))
        for m, sure in elective_matches(norm):
            electives[term].append((elective_kind(norm, m.start()), sure))
    return earliest_only(placed), electives


def elective_kind(norm, at):
    before = norm[max(0, at - 30):at]
    if UNIV_WORD.search(before):
        return "university"
    if FREE_WORD.search(before):
        return "free"
    return "department"


def year_of(path):
    """The newest year named in a file name ('22-23' -> 2022, '2023-2024' -> 2023, '17-18' -> 2017)."""
    name = path.lower()
    years = [int(y) for y in re.findall(r"20\d\d", name)]
    years += [2000 + int(a) for a, _ in re.findall(r"(?<!\d)(\d\d)-(\d\d)(?!\d)", name)]
    old = re.search(r"before|old", name)
    return (0 if old else 1, max(years) if years else 0)


def validate(placed, credits, electives=None):
    """Problems that mean the parse is not a believable term-by-term plan. Each elective slot counts as
    one 3-credit course."""
    electives = electives or {}
    terms = {t: v for t, v in placed.items() if t[1] in ("fall", "spring")}
    problems = []
    if len(terms) < MIN_TERMS:
        problems.append(f"only {len(terms)} terms found")
    for t, codes in sorted(terms.items()):
        slots = len(electives.get(t, []))
        n = len(set(codes)) + slots
        cr = sum(credits.get(c, 3) or 3 for c in set(codes)) + 3 * slots
        if not MIN_CODES_PER_TERM <= n <= MAX_CODES_PER_TERM:
            problems.append(f"year {t[0]} {t[1]}: {n} courses")
        elif not MIN_CREDITS <= cr <= MAX_CREDITS:
            problems.append(f"year {t[0]} {t[1]}: {cr:.0f} credits")
    return problems


# ---------------------------------------------------------------- fallback
def fallback(program_rows):
    """Page course list -> {(year, season): [codes]}: mandatory courses by year digit + prerequisites."""
    mandatory = {}
    for r in program_rows:
        cat = (r["category"] or "").lower()
        if "elective" in cat or "اختيار" in cat:
            continue
        if int(r["code"]) in DOMAIN_G or int(r["code"]) in DOMAIN_H:
            continue        # university electives by definition, whatever the page heading says
        mandatory.setdefault(int(r["code"]), r["prereq"])
    placed = collections.defaultdict(list)
    for code, prereq in mandatory.items():
        digit = int(f"{code:07d}"[4])
        if not 1 <= digit <= 6:
            continue
        pre = {int(c) for c in CODE.findall(prereq or "")}
        same_year = any(int(f"{p:07d}"[4]) == digit for p in pre if p in mandatory)
        placed[(digit, "spring" if same_year else "fall")].append(code)
    return placed


MANDATORY_HEADING = re.compile(r"mandatory|compulsory|required|core|اجباري|الاجبارية|الزامي")
ELECTIVE_HEADING = re.compile(r"elective|اختياري|الاختيارية|اختيارية")


def document_course_lists(text):
    """(mandatory, elective) course sets from a requirements-style document: a code counts as elective
    when the last heading above it says elective, mandatory when it says mandatory/compulsory/core.
    A line counts as a heading when it names one kind and holds no course code."""
    mandatory, elective, mode = set(), set(), None
    for raw in text.splitlines():
        norm, _ = normalize(raw)
        codes = [int(c) for c in CODE.findall(norm)]
        if not codes:
            e, m = ELECTIVE_HEADING.search(norm), MANDATORY_HEADING.search(norm)
            if e and not m:
                mode = "elective"
            elif m and not e:
                mode = "mandatory"
            continue
        if mode == "elective":
            elective.update(codes[:1])
        elif mode == "mandatory":
            mandatory.update(codes[:1])
    return mandatory, elective - mandatory


def fallback_from_codes(mandatory, prereqs=None):
    """Year digit + prerequisites for a bare set of mandatory courses (no prerequisite text known)."""
    rows = [{"code": f"{c:07d}", "category": "", "prereq": (prereqs or {}).get(c, "")} for c in mandatory]
    return fallback(rows)


def elective_list(program_rows):
    """The programme's department electives from its page: tables headed as electives, minus the
    university domains and the university compulsory courses."""
    out = set()
    for r in program_rows:
        cat = (r["category"] or "").lower()
        if ("elective" in cat or "اختيار" in cat) and "univers" not in cat and "جامع" not in cat:
            out.add(int(r["code"]))
    return out - DOMAIN_G - DOMAIN_H - UNIVERSITY_COMPULSORY


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    db = db_courses()
    credits = {c: float(v[1] or 0) for c, v in db.items()}
    by_title = title_map()
    pages = collections.defaultdict(list)
    for r in read_csv(SCRAPED / "program_courses.csv"):
        if r["level"] == "Undergraduate":
            pages[r["program"]].append(r)
    docs = collections.defaultdict(list)
    for r in read_csv(FOLDER / "documents.csv"):
        if r["level"] == "Undergraduate":
            docs[r["program"]].append(FOLDER / r["file"])
    programs = sorted(set(pages) | set(docs))

    cohort_rows, group_rows, program_rows = [], [], []
    groups = {"UNIV_DOMAIN_G": DOMAIN_G, "UNIV_DOMAIN_H": DOMAIN_H}
    for program in programs:
        if program.startswith("Minor-in"):
            program_rows.append({"program": program, "method": "minor (no terms)", "document": "",
                                 "terms": 0, "review": "", "notes": "taken alongside a major; not a cohort"})
            continue
        tried, chosen = [], None
        for path in sorted(set(docs.get(program, [])), key=lambda p: year_of(p.name), reverse=True):
            placed, electives = parse_plan(document_text(path))
            problems = validate(placed, credits, electives)
            tried.append((path, placed, electives, problems))
            if not problems:
                chosen = tried[-1]
                break
        if chosen is None:
            # Follow the plan where one exists: a parse with enough terms and at most MAX_ODD_TERMS
            # odd-looking terms beats year-digit guessing, flagged for a person to check.
            usable = [t for t in tried if not any(p.startswith("only") for p in t[3])
                      and len(t[3]) <= MAX_ODD_TERMS]
            if usable:
                chosen = max(usable, key=lambda t: (-len(t[3]), year_of(t[0].name)))
        notes, review = [], []
        if chosen:
            path, placed, electives, problems = chosen
            method, source = "study plan", "study plan"
            if problems:
                review.append("plan parsed with odd terms: " + "; ".join(problems))
            if tried[0][0] != path:
                review.append("newest document did not parse; an older one is used")
                notes.append(f"newest: {tried[0][0].name}: {'; '.join(tried[0][3][:2])}")
        else:
            path, electives = None, {}
            placed = fallback(pages.get(program, []))
            method, source = "page list: year digit + prerequisites", "year digit + prereq"
            if not placed and tried:
                # No course table on the page: take the mandatory courses from the newest document.
                mand, _ = document_course_lists(document_text(tried[0][0]))
                placed = fallback_from_codes(mand)
                if placed:
                    method = "document course list: year digit"
                    source = "year digit (document list)"
                    review.append("courses taken from a requirements list in the document; "
                                  "mandatory/elective split read from its headings")
            if tried:
                best = min(tried, key=lambda t: len(t[3]))
                notes.append(f"{len(tried)} document(s) did not parse, e.g. {best[0].name}: {'; '.join(best[3][:2])}")
            if not placed:
                review.append("no course list")
        dept_list = elective_list(pages.get(program, []))
        if tried:
            _, doc_electives = document_course_lists(document_text((path or tried[0][0])))
            dept_list |= doc_electives - DOMAIN_G - DOMAIN_H - UNIVERSITY_COMPULSORY
        if dept_list:
            groups[f"DEPT:{program}"] = dept_list
        univ_seen, dropped = 0, []
        for (year, season), codes in sorted(placed.items(), key=lambda kv: (kv[0][0], kv[0][1] != "fall")):
            term = "" if season == "summer" else str(2 * year - (1 if season == "fall" else 0))
            seen = set()
            for code in codes:
                if code in seen:
                    continue
                seen.add(code)
                flags = []
                cid = code
                if code not in db:
                    if code in by_title:
                        cid = by_title[code]
                        flags.append(f"mapped by title from {code:07d}")
                    else:
                        flags.append("not in database")
                cohort_rows.append({"program": program, "year": year, "season": season, "term": term,
                                    "item": "course", "course_id": cid, "group": "", "source": source,
                                    "document": path.name if path else "", "flags": "; ".join(flags)})
            unsure = sum(1 for _, sure in electives.get((year, season), []) if not sure)
            if unsure:
                dropped.append(f"y{year} {season} {unsure}")
            for kind, sure in electives.get((year, season), []):
                if kind == "free" or not sure:
                    continue
                if kind == "university":
                    univ_seen += 1
                    group = "UNIV_DOMAIN_G" if univ_seen == 1 else "UNIV_DOMAIN_H"
                    flag = "" if univ_seen <= 2 else "more than two university electives"
                else:
                    group = f"DEPT:{program}"
                    flag = "" if dept_list else "no elective list on the programme page"
                cohort_rows.append({"program": program, "year": year, "season": season, "term": term,
                                    "item": "elective", "course_id": "", "group": group, "source": source,
                                    "document": path.name if path else "", "flags": flag})
        if univ_seen == 1:
            review.append("one university elective slot found (assigned to Domain G)")
        if dropped:
            notes.append("elective words not counted as slots (type column, legend or wrapped cell): "
                         + ", ".join(dropped))
        if source.startswith("year digit"):
            big = sorted(y for y in {k[0] for k in placed}
                         if sum(len(set(v)) for k, v in placed.items() if k[0] == y) > MAX_YEAR_COURSES)
            if big:
                review.append(f"year(s) {big} list more than {MAX_YEAR_COURSES} courses: the page probably mixes "
                              "concentrations or electives; needs a real term plan")
        n_terms = len({k for k in placed if k[1] != "summer"})
        program_rows.append({"program": program, "method": method, "document": path.name if path else "",
                             "terms": n_terms, "review": "; ".join(review), "notes": "; ".join(notes)})

    for g, members in sorted(groups.items()):
        for c in sorted(members):
            group_rows.append({"group": g, "course_id": c, "in_database": "yes" if c in db else "no"})
    write(OUT / "cohort_courses.csv", cohort_rows)
    write(OUT / "elective_groups.csv", group_rows)
    write(OUT / "programs.csv", program_rows)
    summary(program_rows, cohort_rows)


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summary(program_rows, cohort_rows):
    methods = collections.Counter(r["method"] for r in program_rows)
    print("programmes:", len(program_rows), dict(methods))
    print("needing review:", sum(bool(r["review"]) for r in program_rows))
    flags = collections.Counter(f.split(" from ")[0] for r in cohort_rows for f in r["flags"].split("; ") if f)
    print("cohort rows:", len(cohort_rows), " flags:", dict(flags))


if __name__ == "__main__":
    main()
