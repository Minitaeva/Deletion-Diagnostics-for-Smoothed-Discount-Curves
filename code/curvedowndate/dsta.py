"""Reader of the DSTA file "Yields on DSLs from 2010 onwards" (MTS Amsterdam fixings).

One sheet per calendar year (``Daily_fixing_YYYY``), one row per reference date and loan:

    RefDate | Type | ISIN Code | Description | Maturity | Mid Price | Mid Yield | Duration | Maturity Year

The description carries the coupon ("NETHER 4.000 15/01/37"), the price is a clean mid price
with three decimals and is printed as 0 when there was no fixing, the yield is a fraction.
The package is parsed from its XML with the standard library only.
"""
import io
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date

import pandas as pd

from .bundesbank import isin_valid

TABLE = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
OFFICE = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
COLUMNS = ["RefDate", "Type", "ISIN Code", "Description", "Maturity", "Mid Price", "Mid Yield", "Duration",
           "Maturity Year"]
DESCRIPTION = re.compile(r"^\s*NETHER\s+(\d+(?:\.\d+)?)\s+(\d{2})/(\d{2})/(\d{2,4})\s*$", re.I)
MAX_COLUMNS = 9


@dataclass(frozen=True)
class Fixing:
    date: date
    isin: str
    coupon_pct: float | None      # None when the description is not in the standard form
    maturity: date
    price_clean: float | None     # None when no fixing was printed
    yield_pct: float | None
    duration: float | None
    description: str


def _value(cell):
    kind = cell.get(OFFICE + "value-type")
    if kind == "date":
        return date.fromisoformat(cell.get(OFFICE + "date-value")[:10])
    if kind in ("float", "percentage", "currency"):
        return float(cell.get(OFFICE + "value"))
    if kind == "string":
        return "".join("".join(p.itertext()) for p in cell.findall(TEXT + "p"))
    return None


def _cells(row) -> list:
    """Values of the first MAX_COLUMNS cells of a row, empty cells included."""
    values = []
    for cell in row:
        if cell.tag not in (TABLE + "table-cell", TABLE + "covered-table-cell"):
            continue
        values.extend([_value(cell)] * int(cell.get(TABLE + "number-columns-repeated", "1")))
        if len(values) >= MAX_COLUMNS:
            break
    return values[:MAX_COLUMNS]


def parse_description(description: str) -> tuple[float, date] | None:
    """(coupon in percent, maturity) of "NETHER 4.000 15/01/37" (day/month/year); None if
    the description is not in this form."""
    found = DESCRIPTION.match(description or "")
    if not found:
        return None
    coupon, day, month, year = found.groups()
    return float(coupon), date(int(year) + (2000 if len(year) == 2 else 0), int(month), int(day))


def read_workbook(path, first_year: int | None = None) -> list[Fixing]:
    """Fixings of every sheet from `first_year` on, in file order."""
    fixings = []
    with zipfile.ZipFile(path) as zf, zf.open("content.xml") as stream:
        year, header = None, False
        for event, elem in ET.iterparse(stream, events=("start", "end")):
            if elem.tag == TABLE + "table":
                year = int(elem.get(TABLE + "name").rsplit("_", 1)[1]) if event == "start" else None
                header = False
                elem.clear()
            elif event == "end" and elem.tag == TABLE + "table-row" and year is not None \
                    and (first_year is None or year >= first_year):
                cells = _cells(elem)
                elem.clear()
                if not header:
                    header = cells[:2] == ["RefDate", "Type"]
                    continue
                if not isinstance(cells[0], date):
                    continue               # blank or summary rows
                parsed = parse_description(cells[3]) if isinstance(cells[3], str) else None
                price = cells[5]
                fixings.append(Fixing(
                    date=cells[0], isin=str(cells[2]).strip(), coupon_pct=parsed[0] if parsed else None,
                    maturity=parsed[1] if parsed else None,
                    price_clean=price if price and price > 0 else None,
                    yield_pct=cells[6] * 100 if isinstance(cells[6], float) and price and price > 0 else None,
                    duration=cells[7] if isinstance(cells[7], float) else None,
                    description=cells[3] if isinstance(cells[3], str) else "",
                ))
    return fixings


def fixings_frame(fixings) -> pd.DataFrame:
    return pd.DataFrame([{
        "date": f.date, "isin": f.isin, "description": f.description, "coupon_pct": f.coupon_pct,
        "maturity": f.maturity, "price_clean": f.price_clean, "yield_pct": f.yield_pct,
        "duration": f.duration, "isin_valid": isin_valid(f.isin),
    } for f in fixings])
