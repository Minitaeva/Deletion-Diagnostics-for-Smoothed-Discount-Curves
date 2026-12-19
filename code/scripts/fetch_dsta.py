#!/usr/bin/env python3
"""Download the DSTA file "Yields on DSLs" (MTS fixings, OpenDocument spreadsheet) with a
URL + sha256 manifest.

    python code/scripts/fetch_dsta.py

The file moves when it is updated; the link is read from the DSTA page.  Output:
data/raw/dsta/mts-fixings-publicatie.ods, manifest.json, SHA256SUMS.
"""
import hashlib
import json
import re
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "dsta"
BASE = "https://english.dsta.nl"
PAGE = BASE + "/latest/statistical-information/yields-on-dsls"
DOCUMENT = re.compile(r'href="(/documents/[^"]*/yields-on-dsls-from-2010-onwards)"')
LINK = re.compile(r'href="([^"]*/([^/"]*mts-fixings[^"/]*\.ods))"')
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read(), response.geturl()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    page, _ = get(PAGE)
    documents = DOCUMENT.findall(page.decode("utf-8", errors="replace"))
    if not documents:
        sys.exit("no document page for the fixings on the DSTA page")
    document, _ = get(BASE + documents[0])
    links = LINK.findall(document.decode("utf-8", errors="replace"))
    if not links:
        sys.exit("no link to the fixings file on the DSTA document page")
    href, filename = links[0]
    url = href if href.startswith("http") else BASE + href
    data, final_url = get(url)
    with zipfile.ZipFile(__import__("io").BytesIO(data)) as zf:      # identity check: a spreadsheet package
        if "content.xml" not in zf.namelist() or "mimetype" not in zf.namelist():
            raise ValueError("not an OpenDocument spreadsheet")
    name = "mts-fixings-publicatie.ods"
    (OUT / name).write_bytes(data)
    entry = {
        "file": name, "page": PAGE, "url": final_url, "source_filename": filename, "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (OUT / "manifest.json").write_text(json.dumps([entry], indent=1), encoding="utf-8")
    (OUT / "SHA256SUMS").write_text(f"{entry['sha256']}  {name}\n", encoding="utf-8")
    print(json.dumps(entry, indent=1))


if __name__ == "__main__":
    main()
