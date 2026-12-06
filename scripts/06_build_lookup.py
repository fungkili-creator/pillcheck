#!/usr/bin/env python3
"""Week 1 -- build the drug name / active ingredient lookup table from DailyMed.

For each selected pill type, the NDC candidates from 01_prepare_epillid.py are looked up with the
DailyMed web services (National Library of Medicine):
    GET https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json?ndc=<NDC>
    GET https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/<SETID>/packaging.json
The first gives the label (SPL) set id and title; the second lists the product's active
ingredients and strengths.

Every row must then be checked by a person against the DailyMed label and initialled in the
`verified_by` column -- the app shows this text to pharmacists. Rows that DailyMed cannot
resolve (relabelled or discontinued products are common in older Pillbox data) are left blank
for manual entry.

Usage
-----
python scripts/06_build_lookup.py                        # query DailyMed
python scripts/06_build_lookup.py --offline              # just write the blank template
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pillcheck.lookup import LOOKUP_COLUMNS  # noqa: E402

API = "https://dailymed.nlm.nih.gov/dailymed/services/v2"
FORMS = r"(tablet|capsule|caplet|pill|lozenge|troche)"


def get_json(url: str, retries: int = 3):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                return json.load(r)
        except Exception as e:  # network hiccups / rate limits
            if attempt == retries - 1:
                print(f"  ! {url}: {e}")
                return None
            time.sleep(1.5 * (attempt + 1))


def norm_ndc(s: str) -> str:
    return re.sub(r"[^0-9]", "", s or "")


def lookup_ndc(ndc: str) -> dict | None:
    spls = get_json(f"{API}/spls.json?ndc={urllib.parse.quote(ndc)}")
    if not spls or not spls.get("data"):
        return None
    spl = spls["data"][0]
    row = {"ndc": ndc, "dailymed_setid": spl.get("setid", ""),
           "dailymed_url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={spl.get('setid', '')}"}
    title = spl.get("title", "")
    m = re.match(rf"\s*(.+?)\s+{FORMS}", title, flags=re.I)
    row["drug_name"] = (m.group(1) if m else title.split("[")[0]).strip().title()
    row["dosage_form"] = m.group(2).lower() if m else ""

    pk = get_json(f"{API}/spls/{spl.get('setid')}/packaging.json")
    products = (pk or {}).get("data", {}).get("products", []) if pk else []
    target = norm_ndc(ndc)
    chosen = None
    for p in products:
        code = norm_ndc(p.get("product_code", ""))
        if code and (code == target or target.startswith(code) or code.startswith(target)):
            chosen = p
            break
    chosen = chosen or (products[0] if len(products) == 1 else None)
    if chosen:
        ings = chosen.get("active_ingredients") or []
        row["active_ingredient"] = "; ".join(i.get("name", "").strip().title() for i in ings if i.get("name"))
        row["strength"] = "; ".join(i.get("strength", "").strip() for i in ings if i.get("strength"))
        if chosen.get("product_name"):
            row["drug_name"] = chosen["product_name"].strip().title()
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selected", default=str(ROOT / "data" / "epillid_subset" / "selected_classes.csv"))
    ap.add_argument("--out", default=str(ROOT / "data" / "lookup" / "drug_lookup.csv"))
    ap.add_argument("--offline", action="store_true", help="write the template without calling DailyMed")
    args = ap.parse_args()

    sel = pd.read_csv(args.selected, dtype=str)
    rows = []
    for _, r in sel.iterrows():
        base = {c: "" for c in LOOKUP_COLUMNS}
        base["class_key"] = r["class_key"]
        cands = [c for c in str(r.get("ndc_candidates", "") or "").split(";") if c and c != "nan"]
        base["ndc"] = cands[0] if cands else ""
        if not args.offline:
            print(f"{r['class_key']}: trying {cands}")
            for ndc in cands:
                found = lookup_ndc(ndc)
                if found:
                    base.update(found)
                    print(f"  -> {base['drug_name']} | {base['active_ingredient']} {base['strength']}")
                    break
                time.sleep(0.3)
            else:
                print("  -> not found; fill in manually")
        rows.append(base)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=LOOKUP_COLUMNS).to_csv(out, index=False)
    print(f"\nWrote {out}. Check every row against DailyMed and fill `verified_by` before using the app.")


if __name__ == "__main__":
    main()
