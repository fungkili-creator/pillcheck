"""Drug name / active ingredient lookup table built from DailyMed (plan Sections 4.3 and 6.3)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

LOOKUP_COLUMNS = [
    "class_key",          # classifier class (ePillID pilltype_id)
    "ndc",                # product NDC, e.g. 0093-0058
    "drug_name",          # shown in the app
    "active_ingredient",
    "strength",
    "dosage_form",
    "dailymed_setid",
    "dailymed_url",
    "verified_by",        # team member who checked the row against the DailyMed label
    "din",                # Canadian Drug Identification Number (team pill types; checked in Health Canada DPD)
    "manufacturer",       # labeler / company: the same drug looks different from each manufacturer
]


class DrugLookup:
    def __init__(self, table: Optional[pd.DataFrame] = None):
        self.table = table if table is not None else pd.DataFrame(columns=LOOKUP_COLUMNS)
        self._rows: Dict[str, dict] = {
            str(r["class_key"]): {k: ("" if pd.isna(v) else str(v)) for k, v in r.items()}
            for _, r in self.table.iterrows()
        }

    @classmethod
    def from_csv(cls, path: str | Path) -> "DrugLookup":
        path = Path(path)
        if not path.exists():
            return cls()
        return cls(pd.read_csv(path, dtype=str))

    @staticmethod
    def fallback_name(class_key: str) -> str:
        """'00093-1049-98_CE29E75F' -> 'NDC 00093-1049-98' until the DailyMed name is filled in."""
        k = str(class_key)
        return f"NDC {k.split('_')[0]}" if k[:1].isdigit() and "-" in k else k

    def describe(self, class_key: str) -> dict:
        row = self._rows.get(str(class_key))
        if not row:
            return {"drug_name": self.fallback_name(class_key), "active_ingredient": "", "strength": "",
                    "manufacturer": "", "product_code": self.product_code(class_key)}
        return {
            "drug_name": row.get("drug_name") or self.fallback_name(class_key),
            "active_ingredient": row.get("active_ingredient", ""),
            "strength": row.get("strength", ""),
            "manufacturer": row.get("manufacturer", ""),
            "product_code": self.product_code(class_key),
        }

    def product_code(self, class_key: str) -> str:
        """'DIN 02378620' for Canadian products, 'NDC 00093-1049' for US products, '' if unknown."""
        row = self._rows.get(str(class_key), {})
        if row.get("din"):
            return f"DIN {row['din']}"
        if row.get("ndc"):
            return f"NDC {row['ndc']}"
        k = str(class_key)
        if k[:1].isdigit() and "-" in k:
            return "NDC " + "-".join(k.split("_")[0].split("-")[:2])
        return ""

    def label(self, class_key: str) -> str:
        """Human label for drop-downs: 'Drug (strength)'."""
        d = self.describe(class_key)
        return f"{d['drug_name']} ({d['strength']})" if d["strength"] else d["drug_name"]

    def keys(self) -> List[str]:
        return list(self._rows)
