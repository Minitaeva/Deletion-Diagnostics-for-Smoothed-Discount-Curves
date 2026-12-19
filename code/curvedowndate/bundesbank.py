"""Bundesbank monthly workbooks "Prices and yields of listed Federal securities".

One sheet per business day, named DD.MM.YYYY, with the quotes of all listed Federal
securities. The archive contains two column layouts, which the reader detects row by row:

=======  =========================================  ==============================
field     2021-2025 files                           2026 files
=======  =========================================  ==============================
title     B1                                          A1
header    rows 2-4                                    row 2
data      from row 5                                  from row 3
ISIN      A + B + C (six-digit code in B is a number) A
coupon    D                                           B
descr.    E                                           C
maturity  F, text DD.MM.YYYY                          D, Excel serial number
then      residual life, issue volume, clean price, yield, dirty price
=======  =========================================  ==============================

The workbook is read from its XML with the standard library only, so that the reader
runs under ``python -I`` on downloaded files.
"""
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pandas as pd

MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
ISIN_PATTERN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
ISIN_PREFIX = re.compile(r"^[A-Z]{2}\d{3}$")
SECURITY_CODE = re.compile(r"^[0-9A-Z]{1,6}$")
EXCEL_EPOCH = date(1899, 12, 30)
FOOTNOTE_MIN_LENGTH = 30


@dataclass(frozen=True)
class Quote:
    date: date
    isin: str
    coupon_pct: float
    description: str
    maturity: date
    residual_ym: str
    volume_bn_eur: float | None
    price_clean: float | None
    yield_pct: float | None
    price_dirty: float | None
    row: int

    @property
    def is_green(self) -> bool:
        return bool(re.search(r"\bG\b|Green", self.description))

    @property
    def is_inflation_linked(self) -> bool:
        """Flagged "I/L" or "index."; the security code then ends in I (DBRI, OBLI)."""
        return bool(re.search(r"I/L|index|\b[A-HJ-Z][A-Z]{2,}I\b", self.description))

    @property
    def is_twin(self) -> bool:
        return "TWIN" in self.description

    @property
    def is_conventional(self) -> bool:
        return not (self.is_green or self.is_inflation_linked)


@dataclass
class Sheet:
    name: str
    title: str | None
    layout: str | None
    day: date | None = None
    records: list[Quote] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    @property
    def date(self) -> date:
        return self.day


ISIN_BODY = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}$")


def isin_check_digit(body: str) -> str:
    """ISO 6166 check digit of the first eleven characters (mod 10, weights 2 and 1)."""
    digits = "".join(str(int(c, 36)) for c in body)
    total = 0
    for i, ch in enumerate(reversed(digits)):
        product = int(ch) * (2 if i % 2 == 0 else 1)
        total += product // 10 + product % 10
    return str((10 - total % 10) % 10)


def isin_valid(code: str) -> bool:
    return bool(ISIN_PATTERN.match(code)) and code[-1] == isin_check_digit(code[:-1])


def canonical_isin(code: str) -> str | None:
    """The ISIN with its check digit recomputed; None if the first eleven characters are
    not an ISIN body.  The digit carries no information, so a printed typo or a missing
    digit (observed in the archive) is repaired without any guess."""
    body = code.strip()[:11]
    return body + isin_check_digit(body) if ISIN_BODY.match(body) else None


def _day_from_text(text: str | None) -> date | None:
    """Last d.m.y in the text.  Sheet names are typed by hand and carry typos such as
    07.02.023 or 04.08.22025; the year is read as the nearest plausible 20xx."""
    found = re.findall(r"(\d{1,2})\.(\d{1,2})\.(\d{2,5})(?!\d)", text or "")
    if not found:
        return None
    day, month, year = (int(g) for g in found[-1])
    if year < 1000:
        year += 2000
    elif year > 2100:
        year = int(str(year)[-4:])
    try:
        return date(year, month, day)
    except ValueError:
        return None


def excel_date(value: float) -> date:
    """Calendar date of an Excel serial number (1900 date system)."""
    if abs(value - round(value)) > 1e-6:
        raise ValueError(f"{value!r} is not a whole-day serial number")
    return EXCEL_EPOCH + timedelta(days=int(round(value)))


def _shared_strings(zf) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    return ["".join(t.text or "" for t in si.iter(MAIN + "t"))
            for si in ET.fromstring(zf.read("xl/sharedStrings.xml"))]


def _cell_value(cell, shared):
    """Python value of a cell: text for string cells, float for numbers, None if empty."""
    kind = cell.get("t")
    if kind == "inlineStr":
        return "".join(t.text or "" for t in cell.iter(MAIN + "t"))
    raw = cell.find(MAIN + "v")
    if raw is None or raw.text is None:
        return None
    if kind == "s":
        return shared[int(raw.text)]
    if kind in ("str", "e"):
        return raw.text
    if kind == "b":
        return raw.text == "1"
    if kind == "d":
        return datetime.fromisoformat(raw.text).date()
    return float(raw.text)


def _sheet_rows(root, shared) -> dict[int, dict[int, object]]:
    """Non-empty cells of a sheet as {row: {column index (A = 1): value}}."""
    rows: dict[int, dict[int, object]] = {}
    for cell in root.iter(MAIN + "c"):
        value = _cell_value(cell, shared)
        if value is None or value == "":
            continue
        letters = re.match(r"[A-Z]+", cell.get("r")).group(0)
        column = 0
        for ch in letters:
            column = column * 26 + ord(ch) - 64
        rows.setdefault(int(re.search(r"\d+", cell.get("r")).group()), {})[column] = value
    return rows


def _number(value, what, where) -> float | None:
    """Numeric cell; empty cells and Excel error strings ("#N/A ...") are missing."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{where}: {what} is a boolean")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.strip().startswith("#"):
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        raise ValueError(f"{where}: {what} is not a number: {value!r}") from None


def _maturity(value, where) -> date:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return excel_date(float(value))
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return datetime.strptime(value.strip(), "%d.%m.%Y").date()
    raise ValueError(f"{where}: unreadable maturity {value!r}")


def _text(value) -> str:
    """Cell text; numbers are printed without the decimal point (6.0 -> "6")."""
    if isinstance(value, float):
        return str(int(value))
    return str(value).strip()


def _fields_new(row) -> dict | None:
    """Layout of the 2026 files; None if the row is not a data row."""
    first = row.get(1)
    if not isinstance(first, str) or not ISIN_PATTERN.match(first.strip()):
        return None
    return dict(isin=first, coupon=row.get(2), description=row.get(3), maturity=row.get(4),
                residual=row.get(5), volume=row.get(6), clean=row.get(7), yield_=row.get(8),
                dirty=row.get(9))


def _fields_old(row) -> dict | None:
    """Layout of the 2021-2025 files; the ISIN is re-assembled from its three cells.
    The security code is a number in the older issues and text in the newer ones."""
    prefix, code, check = row.get(1), row.get(2), row.get(3)
    if not isinstance(prefix, str) or not ISIN_PREFIX.match(prefix.strip()) or code is None:
        return None
    code = _text(code)
    if not SECURITY_CODE.match(code):
        raise ValueError(f"security code {code!r} is not a six-character code: {row}")
    return dict(isin=prefix.strip() + code.zfill(6) + _text(check), coupon=row.get(4),
                description=row.get(5), maturity=row.get(6), residual=row.get(7), volume=row.get(8),
                clean=row.get(9), yield_=row.get(10), dirty=row.get(11))


def _is_footnote(row) -> bool:
    first = next(iter(row.values()))
    return isinstance(first, str) and len(first.strip()) >= FOOTNOTE_MIN_LENGTH


def _numeric_cells(row) -> int:
    return sum(isinstance(v, (int, float)) and not isinstance(v, bool) for v in row.values())


def _parse_sheet(name, rows, title) -> Sheet:
    """Rows above the table (title, header) are skipped; a row with three or more numbers
    that fits no layout is an error, so that a data row is never dropped silently.

    The quote day is the date in the title (a formula output); a sheet name that spells
    another day is reported.  ISINs are stored with a recomputed check digit.
    """
    titled = _day_from_text(title)
    named = _day_from_text(name)
    if titled is None and named is None:
        raise ValueError(f"sheet {name}: no date in the title or the name")
    sheet = Sheet(name, title, None, titled or named)
    if titled and named and titled != named:
        sheet.issues.append(f"sheet name spells {named}; day {sheet.day} taken from the title")
    parser = None
    for r in sorted(rows):
        row = rows[r]
        where = f"sheet {name} row {r}"
        if parser is None:
            for candidate in (_fields_new, _fields_old):
                parsed = candidate(row)
                if parsed is not None:
                    parser = candidate
                    sheet.layout = candidate.__name__.removeprefix("_fields_")
                    break
            if parser is None:
                if _numeric_cells(row) >= 3:
                    raise ValueError(f"{where}: numeric row that fits no layout: {row}")
                continue
        else:
            parsed = parser(row)
            if parsed is None:
                if _is_footnote(row):
                    continue
                raise ValueError(f"{where}: unexpected row inside the table: {row}")
        isin = canonical_isin(parsed["isin"])
        if isin is None:
            raise ValueError(f"{where}: {parsed['isin']!r} is not an ISIN, the layout is probably mis-read")
        if not parsed["isin"].strip().startswith(isin):
            sheet.issues.append(f"row {r}: ISIN printed as {parsed['isin'].strip()}, read as {isin}")
        description = parsed["description"]
        if not isinstance(description, str):
            raise ValueError(f"{where}: missing description {parsed}")
        coupon = _number(parsed["coupon"], "coupon", where)
        clean = _number(parsed["clean"], "clean price", where)
        dirty = _number(parsed["dirty"], "dirty price", where)
        if coupon is None or clean is None or dirty is None:
            sheet.issues.append(f"row {r} {isin}: incomplete quote "
                                f"(coupon={coupon}, clean={clean}, dirty={dirty})")
        residual = parsed["residual"]
        sheet.records.append(Quote(
            date=sheet.day, isin=isin, coupon_pct=coupon, description=description.strip(),
            maturity=_maturity(parsed["maturity"], where),
            residual_ym="" if residual is None else str(residual).strip(),
            volume_bn_eur=_number(parsed["volume"], "issue volume", where), price_clean=clean,
            yield_pct=_number(parsed["yield_"], "yield", where), price_dirty=dirty, row=r,
        ))
    if sheet.layout is None:
        raise ValueError(f"sheet {name}: no data row found")
    return sheet


def read_workbook(path) -> list[Sheet]:
    """All daily sheets of one monthly workbook, in workbook order."""
    with zipfile.ZipFile(path) as zf:
        shared = _shared_strings(zf)
        targets = {rel.get("Id"): rel.get("Target")
                   for rel in ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))}
        sheets = []
        for sh in ET.fromstring(zf.read("xl/workbook.xml")).iter(MAIN + "sheet"):
            target = targets[sh.get(REL_ID)]
            target = target.lstrip("/") if target.startswith("/") else "xl/" + target
            rows = _sheet_rows(ET.fromstring(zf.read(target)), shared)
            title = next((v for v in rows.get(1, {}).values() if isinstance(v, str)
                          and "Prices and yields" in v), None)
            sheets.append(_parse_sheet(sh.get("name"), rows, title))
        return sheets


def quotes_frame(sheets) -> pd.DataFrame:
    """Daily quotes of several workbooks as one table, with the issue-type flags."""
    rows = [{
        "date": q.date, "isin": q.isin, "coupon_pct": q.coupon_pct, "description": q.description,
        "maturity": q.maturity, "residual_ym": q.residual_ym, "volume_bn_eur": q.volume_bn_eur,
        "price_clean": q.price_clean, "yield_pct": q.yield_pct, "price_dirty": q.price_dirty,
        "is_green": q.is_green, "is_inflation_linked": q.is_inflation_linked, "is_twin": q.is_twin,
        "is_conventional": q.is_conventional, "layout": s.layout,
    } for s in sheets for q in s.records]
    return pd.DataFrame(rows)
