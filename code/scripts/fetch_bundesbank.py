#!/usr/bin/env python3
"""Download the monthly Bundesbank workbooks "Prices and yields of listed Federal
securities" (XLSX, one sheet per business day) with a URL + sha256 manifest.

    python code/scripts/fetch_bundesbank.py --start 2021-01 --end 2026-11

Files go to data/raw/bundesbank/<YYYY-MM>-excel-data.xlsx (not under version control);
the manifest data/raw/bundesbank/manifest.json records URL, document id, size and sha256
of every file and is the citation for the raw inputs. Months already present with the
recorded hash are skipped; the current month is excluded because it is still accruing.
"""
import argparse
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "bundesbank"
BASE = "https://www.bundesbank.de"
LISTING = BASE + "/action/en/810710/bbksearch?pageNumString={page}"
LINK = re.compile(r'href="(/resource/blob/(\d+)/[0-9a-f]{32}/[0-9A-F]{32}/(\d{4}-\d{2})-excel-data\.xlsx)"')
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
PAUSE_SECONDS = 0.6
MAX_PAGES = 60


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def months(start, end):
    year, month = (int(x) for x in start.split("-"))
    last_year, last_month = (int(x) for x in end.split("-"))
    while (year, month) <= (last_year, last_month):
        yield f"{year}-{month:02d}"
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def find_links(wanted):
    """Monthly XLSX links of the archive listing, by month; pages are read until all
    wanted months are found or the archive is exhausted."""
    found = {}
    for page in range(MAX_PAGES):
        html = get(LISTING.format(page=page)).decode("utf-8", errors="replace")
        links = LINK.findall(html)
        if not links:
            break
        for href, docid, month in links:
            if month in wanted:
                found[month] = (href, docid)
        if len(found) == len(wanted):
            break
        time.sleep(PAUSE_SECONDS)
    return found


def download(href):
    data = get(BASE + href)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:  # identity check before anything is stored
        if "xl/workbook.xml" not in zf.namelist():
            raise ValueError("not a spreadsheet workbook")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--refresh", action="store_true", help="download again even if present")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    manifest = {e["month"]: e for e in json.loads(manifest_path.read_text(encoding="utf-8"))} \
        if manifest_path.exists() else {}
    wanted = list(months(args.start, args.end))
    links = find_links(wanted)
    missing = [m for m in wanted if m not in links]
    if missing:
        sys.exit(f"months not found in the archive listing: {missing}")
    for month in wanted:
        href, docid = links[month]
        path = OUT / f"{month}-excel-data.xlsx"
        if path.exists() and month in manifest and not args.refresh:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest == manifest[month]["sha256"]:
                print(f"{month} present {digest[:12]}")
                continue
        data = download(href)
        path.write_bytes(data)
        entry = {
            "month": month, "url": BASE + href, "docid": int(docid), "file": path.name,
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        manifest[month] = entry
        manifest_path.write_text(json.dumps([manifest[k] for k in sorted(manifest)], indent=1), encoding="utf-8")
        print(f"{month} fetched {entry['bytes']} B {entry['sha256'][:12]}")
        time.sleep(PAUSE_SECONDS)
    lines = [f"{manifest[m]['sha256']}  {manifest[m]['file']}" for m in sorted(manifest)]
    (OUT / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
