"""Made-up survey datasets for tests, built in memory. No file is committed.

Every comment is invented: halls, advisors, and dishes are fictional
("Testwood Hall", "Advisor Zed", "the Mock Cafe"). Nothing here comes from
the UDS file. The builders return rows (list of dicts) and file bytes.
"""
from __future__ import annotations

import csv
import io
import random
import zipfile
from datetime import date
from xml.sax.saxutils import escape

# ---------------------------------------------------------------- Dataset A
HOUSING_QUESTION = "What would improve your campus housing experience?"
HOUSING_COLUMNS = ["ResponseID", "Comment", "SurveyYear", "Submitted", "College", "Campus", "Gender", "Ethnicity", "Notes"]
HOUSING_COLLEGES = ["College of Arts", "College of Science", "College of Business", "College of Nursing"]

_HOUSING_TEXT = {
    "cost": [
        "Rent at the made-up Testwood Hall is too expensive for most students on a budget.",
        "Lower the housing cost, the fees at Sample Tower keep going up every term.",
        "The price of a single room is far too high, cheaper rent would help a lot.",
        "Housing costs eat my whole budget, the rent should be more affordable.",
    ],
    "distance": [
        "Testwood Hall is a long walk from class, the distance to the lecture halls is too far.",
        "Living closer to campus would help, the commute to class takes forty minutes.",
        "The dorm is too far from the science buildings, the distance makes me late.",
    ],
    "maintenance": [
        "Maintenance takes weeks to fix a broken heater in Sample Tower.",
        "The maintenance team never answers repair requests about the leaking sink.",
        "Faster maintenance and repairs would improve the made-up Pretend Commons a lot.",
    ],
    "roommates": [
        "Better roommate matching please, my roommate and I have nothing in common.",
        "Let students pick roommates, random roommates caused constant conflict.",
        "A roommate agreement form would help, my roommates never clean up.",
    ],
    "noise": [
        "Quiet hours are ignored and the noise from the hallway keeps me awake.",
        "The building is too noisy at night, enforce the noise rules in Testwood Hall.",
        "Thin walls mean constant noise from neighbors, soundproofing would help.",
    ],
}
HOUSING_TYPOS = [
    "The maintenence crew is slow to fix anything in the pretend dorm.",
    "My rommates are loud and messy, better matching would help.",
    "Rent is expensve for what you get in Sample Tower.",
]
HOUSING_ONE_WORD = ["Fine", "Nothing", "Cheaper"]
HOUSING_DUPLICATE = "Rent at the made-up Testwood Hall is too expensive for most students on a budget."


def housing_rows() -> list[dict]:
    """Dataset A: 60 rows. 3 blank, 2 n/a, 3 one-word, 2 duplicates, 3 typos; one college has 5 rows."""
    rng = random.Random(41)
    texts: list[str] = []
    themes = list(_HOUSING_TEXT)
    index = 0
    while len(texts) < 47:
        theme = themes[index % len(themes)]
        pool = _HOUSING_TEXT[theme]
        texts.append(pool[(index // len(themes)) % len(pool)] + ("" if index < 16 else f" (respondent {index})"))
        index += 1
    texts += HOUSING_TYPOS + HOUSING_ONE_WORD + [HOUSING_DUPLICATE, HOUSING_DUPLICATE] + ["n/a", "N/A"] + ["", "", ""]
    assert len(texts) == 60, len(texts)
    colleges = [HOUSING_COLLEGES[3]] * 5 + [HOUSING_COLLEGES[i % 3] for i in range(55)]
    rng.shuffle(colleges)
    campuses = ["Main Campus", "North Campus"]
    rows = []
    for number, text in enumerate(texts, start=1):
        year = 2022 + (number % 4)
        rows.append(
            {
                "ResponseID": f"H{number:03d}",
                "Comment": text,
                "SurveyYear": str(year),
                "Submitted": date(year, 1 + number % 12, 1 + number % 28).isoformat(),
                "College": colleges[number - 1],
                "Campus": campuses[number % 2],
                "Gender": ["Woman", "Man", "Nonbinary"][number % 3],
                "Ethnicity": ["Group A", "Group B", "Group C"][number % 3],
                "Notes": "",
            }
        )
    return rows


# ---------------------------------------------------------------- Dataset B
ADVISING_QUESTION = "Did academic advising help you? Please explain."
ADVISING_COLUMNS = ["ID", "Response", "Year", "School", "Level"]
ADVISING_SCHOOLS = ["School of Engineering", "School of Arts", "School of Health"]
_OPENINGS = ["Yes,", "Yes.", "No,", "No.", "Yes and no,", "Not sure,"]
_ADVISING_REASONS = {
    "scheduling": "scheduling a meeting with Advisor Zed was easy and the appointment times fit my classes.",
    "career": "the career help in the pretend advising office pointed me to internships and jobs.",
    "slow": "replies to my emails were slow and took weeks to come back from the mock office.",
    "helpful": "my helpful advisor explained every requirement in plain words.",
}


def advising_rows() -> list[dict]:
    """Dataset B: 60 rows of yes/no/mixed/unsure openings followed by a reason."""
    reasons = list(_ADVISING_REASONS)
    rows = []
    for number in range(1, 61):
        opening = _OPENINGS[number % len(_OPENINGS)]
        reason = reasons[number % len(reasons)]
        rows.append(
            {
                "ID": str(5000 + number),
                "Response": f"{opening} {_ADVISING_REASONS[reason]}",
                "Year": str(2021 + number % 4),
                "School": ADVISING_SCHOOLS[number % 3],
                "Level": "Undergraduate" if number % 2 else "Graduate",
            }
        )
    return rows


# ---------------------------------------------------------------- Dataset C
DINING_QUESTION = "How would you rate campus dining? Please explain."
DINING_COLUMNS = ["RespID", "Rating", "Explain", "Term"]
_DINING_TEXT = {
    1: "The Mock Cafe food was cold and the lines were far too long.",
    2: "Pretend Diner meals were bland and overpriced for the portion.",
    3: "The made-up dining hall is fine, nothing special about the menu.",
    4: "Good variety at the Mock Cafe and the staff were friendly.",
    5: "Excellent fresh food at the pretend dining hall, I loved the salad bar.",
}
DINING_RATINGS = [1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 4, 3, 2, 1, 5, 4, 3] * 2


def dining_rows() -> list[dict]:
    """Dataset C: 40 rows with a 1-5 rating and an explanation."""
    rows = []
    for number, rating in enumerate(DINING_RATINGS, start=1):
        rows.append(
            {
                "RespID": f"D{number:02d}",
                "Rating": str(rating),
                "Explain": f"{_DINING_TEXT[rating]} (diner {number})",
                "Term": ["Fall 2024", "Spring 2025"][number % 2],
            }
        )
    return rows


# ---------------------------------------------------------------- Builders
def to_csv(rows: list[dict], columns: list[str], encoding: str = "utf-8", bom: bool = False) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buffer.getvalue().encode(encoding)
    return (b"\xef\xbb\xbf" + data) if bom else data


def _col(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(65 + rest) + name
    return name


def _serial(day: date) -> int:
    return (day - date(1899, 12, 30)).days


def to_xlsx(rows: list[dict], columns: list[str]) -> bytes:
    """A minimal real .xlsx: shared strings for most text, inline strings for the comment
    column, the year as text, the Submitted date as an Excel serial with a date style,
    and the Notes column left empty (no cells at all)."""
    shared: list[str] = []
    lookup: dict[str, int] = {}

    def share(text: str) -> int:
        if text not in lookup:
            lookup[text] = len(shared)
            shared.append(text)
        return lookup[text]

    sheet_rows = []
    for row_index, values in enumerate([dict(zip(columns, columns))] + rows, start=1):
        cells = []
        for col_index, column in enumerate(columns):
            ref = f"{_col(col_index)}{row_index}"
            value = values.get(column, "")
            if row_index > 1 and column == "Notes":
                continue  # an empty column: no cells
            if value == "":
                continue
            if row_index > 1 and column == "Submitted":
                cells.append(f'<c r="{ref}" s="1"><v>{_serial(date.fromisoformat(value))}</v></c>')
            elif row_index > 1 and column in ("Comment", "Response", "Explain"):
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{escape(value)}</t></is></c>')
            else:
                # Everything else, including the year, is stored as text (a shared string).
                cells.append(f'<c r="{ref}" t="s"><v>{share(value)}</v></c>')
        sheet_rows.append(f'<row r="{row_index}">{"".join(cells)}</row>')
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    files = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '</Types>'
        ),
        "_rels/.rels": (
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            '</Relationships>'
        ),
        "xl/workbook.xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="{main}" xmlns:r="{rel}">'
            '<sheets><sheet name="Responses" sheetId="1" r:id="rId1"/></sheets></workbook>'
        ),
        "xl/_rels/workbook.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
            '</Relationships>'
        ),
        "xl/styles.xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><styleSheet xmlns="{main}">'
            '<cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="14" applyNumberFormat="1"/></cellXfs></styleSheet>'
        ),
        "xl/sharedStrings.xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><sst xmlns="{main}" count="{len(shared)}" uniqueCount="{len(shared)}">'
            + "".join(f'<si><t xml:space="preserve">{escape(text)}</t></si>' for text in shared)
            + "</sst>"
        ),
        "xl/worksheets/sheet1.xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="{main}"><sheetData>'
            + "".join(sheet_rows)
            + "</sheetData></worksheet>"
        ),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


# ---------------------------------------------------------------- Bad inputs
def bad_inputs() -> dict[str, tuple[str, bytes]]:
    """Name -> (file name, bytes) for the upload error cases."""
    latin = to_csv(
        [{"ID": "1", "Name": "José Núñez", "Comment": "The made-up café in Testwood Hall needs longer hours."},
         {"ID": "2", "Name": "Zoë Müller", "Comment": "Señora Pretend runs the best résumé workshop on the fake campus."}],
        ["ID", "Name", "Comment"],
        encoding="latin-1",
    )
    bom = to_csv(
        [{"ID": "1", "Name": "José Núñez", "Comment": "The made-up café in Testwood Hall needs longer hours."},
         {"ID": "2", "Name": "Zoë Müller", "Comment": "Señora Pretend runs the best résumé workshop on the fake campus."}],
        ["ID", "Name", "Comment"],
        bom=True,
    )
    numbers_only = to_csv([{"ID": str(n), "Score": str(n * 3), "Year": "2024"} for n in range(1, 8)], ["ID", "Score", "Year"])
    return {
        "empty": ("empty.csv", b""),
        "no_text": ("numbers.csv", numbers_only),
        "bom": ("bom.csv", bom),
        "latin1": ("latin1.csv", latin),
        "wrong_extension": ("survey.pdf", to_csv(housing_rows(), HOUSING_COLUMNS)),
    }
