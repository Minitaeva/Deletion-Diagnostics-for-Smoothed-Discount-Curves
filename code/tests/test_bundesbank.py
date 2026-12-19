"""Reader of the Bundesbank monthly workbooks: both layouts, ISIN assembly, flags."""
import datetime as dt
import zipfile
from pathlib import Path

import pytest

from curvedowndate.bundesbank import (
    Quote, excel_date, isin_check_digit, isin_valid, quotes_frame, read_workbook,
)

PROBE = Path(__file__).resolve().parents[2] / "data" / "raw" / "probe" / "bbk_de"


def write_workbook(path, sheets, shared=True):
    """Minimal XLSX package; `sheets` maps sheet name to rows of {column letter: value}.

    Strings go to a shared-string table (`shared=True`, layout of the 2021-2025 files)
    or into inline strings (2026 files); numbers are written as <v>."""
    strings, index = [], {}

    def cell_xml(ref, value):
        if value is None:
            return ""                              # an empty cell
        if isinstance(value, str):
            if shared:
                key = value
                index.setdefault(key, len(strings))
                if index[key] == len(strings):
                    strings.append(key)
                return f'<c r="{ref}" t="s"><v>{index[key]}</v></c>'
            return f'<c r="{ref}" t="inlineStr"><is><t>{value}</t></is></c>'
        return f'<c r="{ref}"><v>{value}</v></c>'

    names = list(sheets)
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    files = {
        "[Content_Types].xml": "<Types/>",
        "_rels/.rels": "<Relationships/>",
        "xl/workbook.xml": "<workbook xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" "
                           "xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\"><sheets>"
                           + "".join(f'<sheet name="{n}" sheetId="{i}" r:id="rId{i}"/>' for i, n in enumerate(names, 1))
                           + "</sheets></workbook>",
        "xl/_rels/workbook.xml.rels": "<Relationships>"
                                      + "".join(f'<Relationship Id="rId{i}" Target="worksheets/sheet{i}.xml"/>'
                                                for i in range(1, len(names) + 1)) + "</Relationships>",
    }
    for i, (name, rows) in enumerate(sheets.items(), 1):
        xml = f'<worksheet xmlns="{ns}"><sheetData>'
        for r, row in enumerate(rows, 1):
            cells = "".join(cell_xml(f"{col}{r}", value) for col, value in row.items())
            xml += f'<row r="{r}">{cells}</row>' if cells else f'<row r="{r}"/>'
        files[f"xl/worksheets/sheet{i}.xml"] = xml + "</sheetData></worksheet>"
    if shared:  # written after the sheets, which fill the string table
        files["xl/sharedStrings.xml"] = f'<sst xmlns="{ns}">' + "".join(f"<si><t>{s}</t></si>" for s in strings) + "</sst>"
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)


OLD_ROWS = [
    {"B": "Prices and yields of listed Federal securities as of 15.03.21"},
    {"G": "Residual", "H": "Issue", "I": "Price 3)", "K": " "},
    {"B": "ISIN 1)", "E": "Issue 2)  4)", "F": "Maturity", "J": "Yield"},
    {"F": "date", "G": "y/m", "H": "€ billion", "I": 44270, "K": " "},
    {"A": "DE000", "B": 113544, "C": "0", "D": 3.25, "E": "Bund 11", "F": "04.07.2021", "G": "0 / 3",
     "H": 19, "I": 101.165, "J": -0.6294651632413718, "K": 103.44445205479452},
    {"A": "DE000", "B": 103054, "C": "2", "D": 0.1, "E": "Bund 12 index.", "F": "15.04.2023", "G": "2 / 1",
     "H": 16.5, "I": 103.75, "J": -1.6574474754669999, "K": 112.45783008082192},
    {"A": "DE000", "B": 110231, "C": "7", "D": 1.5, "E": "Bund 13 II", "F": "15.05.2023", "G": "2 / 2",
     "H": 22.5, "I": 104.838, "J": -0.7126019861071641, "K": 106.09553424657435},
    {"A": "DE000", "B": "BU2D01", "C": "2", "D": 2.9, "E": "DBR 2.9 08/15/56", "F": "15.08.2056", "G": "29 / 9",
     "H": 37, "I": 84.16, "J": 3.79601, "K": 84.69232876712329},
    {"A": "1) The six-digit part of the ISIN in bold print is the same as the current German security identification number"},
]

NEW_ROWS = [
    {"A": "Prices and yields of listed Federal securities as of 19.10.2026"},
    {"A": "ISIN", "B": "Coupon", "C": "Description\n1)", "D": "Maturity", "I": "Dirty price"},
    {"A": "DE000BU22072", "B": 2, "C": "BKO 2 12/10/26", "D": 46366, "E": "0/1", "F": 19, "G": 99.923,
     "H": 2.548118, "I": 101.6490273972603},
    {"A": "DE0001030740", "B": 1.3, "C": "OBL 1.3 10/15/27 G", "D": 46675, "E": "0/11", "F": 10.5, "G": 98.41,
     "H": 2.963768, "I": 98.4313698630137},
    {"A": "DE0001102614", "B": 1.8, "C": "DBR 1.8 08/15/53 TWIN", "D": 56111, "E": "26/9", "F": 36.5, "G": 66.64,
     "H": 3.80643, "I": 66.97041095890411},
    {"A": "DE0001030559", "B": 0.5, "C": "DBRI 0.5 04/15/30 I/L", "D": 47588, "G": 99.03, "I": 132.77},
    {"A": "DE0001102572", "B": 0, "C": "DBR 0 08/15/52", "D": 55746, "E": "25/9", "F": 38, "H": 3.773818},
    {"A": "1) BKO = Federal Treasury note, OBL = Five-year Federal note, DBR = Federal bond"},
]


def test_isin_check_digit():
    assert isin_valid("DE0001102416")
    assert isin_valid("DE000BU2D012")
    assert not isin_valid("DE0001102417")
    assert not isin_valid("DE000BU2D01")


def test_excel_serial():
    assert excel_date(44270) == dt.date(2021, 3, 15)
    assert excel_date(46366) == dt.date(2026, 12, 10)
    with pytest.raises(ValueError):
        excel_date(44270.5)


def test_old_layout_assembles_isin_and_flags(tmp_path):
    path = tmp_path / "2021-03-excel-data.xlsx"
    write_workbook(path, {"15.03.2021": OLD_ROWS})
    sheet, = read_workbook(path)
    assert sheet.layout == "old"
    assert sheet.date == dt.date(2021, 3, 15)
    assert sheet.issues == []
    first = sheet.records[0]
    assert isinstance(first, Quote)
    assert first.isin == "DE0001135440"
    assert first.maturity == dt.date(2021, 7, 4)
    assert first.price_dirty == pytest.approx(103.44445205479452)
    assert first.residual_ym == "0 / 3"
    text_isin = sheet.records[3].isin          # six-digit code stored as text
    assert text_isin == "DE000BU2D012" and isin_valid(text_isin)
    kinds = [(q.description, q.is_conventional, q.is_green, q.is_inflation_linked) for q in sheet.records]
    assert kinds[0] == ("Bund 11", True, False, False)
    assert kinds[1] == ("Bund 12 index.", False, False, True)
    assert kinds[2] == ("Bund 13 II", True, False, False)   # Roman numeral is not an I/L flag


def test_new_layout_inline_strings_and_flags(tmp_path):
    path = tmp_path / "2026-10-excel-data.xlsx"
    write_workbook(path, {"19.10.2026": NEW_ROWS}, shared=False)
    sheet, = read_workbook(path)
    assert sheet.layout == "new"
    assert [q.isin for q in sheet.records] == ["DE000BU22072", "DE0001030740", "DE0001102614",
                                               "DE0001030559", "DE0001102572"]
    assert [q.description for q in sheet.records] == ["BKO 2 12/10/26", "OBL 1.3 10/15/27 G",
                                                      "DBR 1.8 08/15/53 TWIN", "DBRI 0.5 04/15/30 I/L", "DBR 0 08/15/52"]
    assert [q.is_green for q in sheet.records] == [False, True, False, False, False]
    assert [q.is_twin for q in sheet.records] == [False, False, True, False, False]
    assert [q.is_inflation_linked for q in sheet.records] == [False, False, False, True, False]
    assert sheet.records[0].maturity == dt.date(2026, 12, 10)
    assert sheet.records[3].price_dirty == pytest.approx(132.77)
    assert len(sheet.issues) == 1 and "incomplete quote" in sheet.issues[0]
    assert sheet.records[4].price_clean is None and sheet.records[4].yield_pct == pytest.approx(3.773818)
    frame = quotes_frame([sheet])
    assert list(frame.columns[:3]) == ["date", "isin", "coupon_pct"]
    assert frame["is_conventional"].tolist() == [True, False, True, False, True]


def test_missing_description_is_an_error(tmp_path):
    rows = [dict(NEW_ROWS[0]), dict(NEW_ROWS[1]), {"A": "DE000BU22072", "B": 2, "D": 46366, "G": 99.923, "I": 101.649}]
    path = tmp_path / "no-description.xlsx"
    write_workbook(path, {"19.10.2026": rows}, shared=False)
    with pytest.raises(ValueError, match="missing description"):
        read_workbook(path)


def test_numeric_row_outside_every_layout_is_an_error(tmp_path):
    path = tmp_path / "broken.xlsx"
    write_workbook(path, {"01.06.2023": [{"A": "x", "B": 1, "C": 2, "D": 3, "E": "text"}]})
    with pytest.raises(ValueError, match="fits no layout"):
        read_workbook(path)


def test_isin_check_digit_is_recomputed_and_the_repair_logged(tmp_path):
    """The source prints a wrong digit, no digit at all, or '#N/A' in the digit cell.
    The digit is a function of the first eleven characters, so the ISIN is recovered
    without any guess and the repair is listed in the sheet issues."""
    rows = [dict(NEW_ROWS[0]), dict(NEW_ROWS[1]), dict(NEW_ROWS[2])]
    rows[2]["A"] = "DE000BU22073"                     # wrong check digit
    path = tmp_path / "typo.xlsx"
    write_workbook(path, {"19.10.2026": rows}, shared=False)
    sheet, = read_workbook(path)
    assert sheet.records[0].isin == "DE000BU22072"
    assert sheet.issues == ["row 3: ISIN printed as DE000BU22073, read as DE000BU22072"]
    old = [dict(r) for r in OLD_ROWS]
    old[6] = {**old[6], "B": "BU2Z03", "C": None}      # digit not printed
    old[7] = {**old[7], "C": "#N/A"}                   # formula error in the digit cell
    write_workbook(path, {"15.03.2021": old})
    sheet, = read_workbook(path)
    assert [q.isin for q in sheet.records[2:4]] == ["DE000BU2Z03" + isin_check_digit("DE000BU2Z03"),
                                                    "DE000BU2D01" + isin_check_digit("DE000BU2D01")]
    assert [issue.split(":")[0] for issue in sheet.issues] == ["row 7", "row 8"]


def test_security_code_outside_the_code_alphabet_is_an_error(tmp_path):
    old = [dict(r) for r in OLD_ROWS]
    old[4]["B"] = "Bund 11"                            # the columns have shifted
    path = tmp_path / "shifted.xlsx"
    write_workbook(path, {"15.03.2021": old})
    with pytest.raises(ValueError, match="six-character code"):
        read_workbook(path)


def test_sheet_day_comes_from_the_title_when_the_name_is_misspelt(tmp_path):
    path = tmp_path / "misspelt.xlsx"
    write_workbook(path, {"07.02.023": OLD_ROWS})      # title says: as of 15.03.21
    sheet, = read_workbook(path)
    assert sheet.day == dt.date(2021, 3, 15) and sheet.records[0].date == dt.date(2021, 3, 15)
    assert sheet.issues == ["sheet name spells 2023-02-07; day 2021-03-15 taken from the title"]
    write_workbook(path, {"15.3.21": OLD_ROWS})        # the same day, spelled another way
    sheet, = read_workbook(path)
    assert sheet.day == dt.date(2021, 3, 15) and sheet.issues == []


def test_excel_error_cells_are_missing_values(tmp_path):
    rows = [dict(NEW_ROWS[0]), dict(NEW_ROWS[1]), dict(NEW_ROWS[2])]
    rows[2]["H"] = "#N/A Requesting Data..."
    rows[2]["I"] = "#N/A Requesting Data..."
    path = tmp_path / "error-cells.xlsx"
    write_workbook(path, {"19.10.2026": rows}, shared=False)
    sheet, = read_workbook(path)
    last = sheet.records[-1]
    assert last.price_clean == pytest.approx(99.923) and last.price_dirty is None and last.yield_pct is None
    assert len(sheet.issues) == 1 and "incomplete quote" in sheet.issues[0]


@pytest.mark.skipif(not (PROBE / "bbk_2026-10_excel-data.xlsx").exists(), reason="probe sample absent")
def test_probe_workbooks_parse_completely():
    expected = {"2021-03": (23, "old"), "2023-06": (22, "old"), "2025-09": (22, "old"), "2026-10": (22, "new")}
    for month, (count, layout) in expected.items():
        sheets = read_workbook(PROBE / f"bbk_{month}_excel-data.xlsx")
        assert len(sheets) == count and {s.layout for s in sheets} == {layout}
        assert all(s.issues == [] for s in sheets)
        assert all(isin_valid(q.isin) for s in sheets for q in s.records)
        assert all(q.price_dirty is not None for s in sheets for q in s.records)
    october = {s.name: s for s in read_workbook(PROBE / "bbk_2026-10_excel-data.xlsx")}
    day = october["19.10.2026"].records
    assert len(day) == 80
    bond = next(q for q in day if q.isin == "DE0001102416")
    assert (bond.coupon_pct, bond.maturity, bond.price_clean) == (0.25, dt.date(2027, 2, 15), 99.239)
    assert bond.price_dirty == pytest.approx(99.40886301369864)
    assert sum(q.is_green for q in day) == 9 and sum(q.is_inflation_linked for q in day) == 3
