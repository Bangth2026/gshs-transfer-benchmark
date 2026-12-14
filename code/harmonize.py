"""Harmonise GSHS public-use files from several countries into one analysis table.

GSHS question numbers (Q24, QN24, ...) differ between countries and waves, so
items are matched on their variable *labels*, not on their names. Every
canonical item below is defined by a regular expression applied to the label
of the dichotomous "QN" (or lowercase "qn") variables that WHO/CDC ship with
every public-use file. Items a country did not ask stay missing (NaN); the
models treat missingness explicitly.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# canonical name -> (module, regex on QN label). Order matters only for display.
ITEMS: dict[str, tuple[str, str]] = {
    # Only items whose *definition* is identical in the two GSHS labelling
    # conventions (2003-2013 "Went hungry most of time/always ..." and
    # 2014+ "Most of the time or always went hungry") are kept. Diet, tooth
    # brushing and physical-activity QN items changed definition between
    # conventions (e.g. "Ate fruit 2+ times/day" vs "Did not eat fruit") and are
    # therefore excluded from the harmonised set.
    # mental health (outcomes and predictors)
    "lonely":         ("mental", r"lonely"),
    "worry_sleep":    ("mental", r"worr(y|ied).*(sleep|could not)"),
    "suic_ideation":  ("mental", r"considered (attempting )?suicide"),
    "suic_plan":      ("mental", r"suicide plan|plan about how"),
    "suic_attempt":   ("mental", r"attempt(ed)? suicide"),
    # social and protective factors
    "no_friends":     ("social", r"no close friends|not have any close friends"),
    "truancy":        ("social", r"miss(ed)? (classes|school)"),
    "peers_kind":     ("social", r"kind|students in their school were"),
    "par_homework":   ("social", r"homework|checked to s"),
    "par_understand": ("social", r"understo+d|understand"),
    "par_know":       ("social", r"free time|really knew"),
    "par_privacy":    ("social", r"go thru|go through|went through"),
    # violence and injury
    "attacked":       ("violence", r"attacked"),
    "fight":          ("violence", r"in (a )?(physical )?fight"),
    "injured":        ("violence", r"seriously injured"),
    "bullied":        ("violence", r"^bullied 1\+|^were bullied$"),
    # hunger and hygiene
    "hungry":         ("hygiene", r"hungry"),
    "hand_before":    ("hygiene", r"hands before eating"),
    "hand_toilet":    ("hygiene", r"hands after (toilet|using)"),
    "soap":           ("hygiene", r"soap"),
    # substance use
    "smoke_early":    ("substance", r"first smoked|first cigarette|cigarette before age 14"),
    "smoke":          ("substance", r"smoked cigarettes 1\+|currently smoked"),
    "other_tobacco":  ("substance", r"other tobacco|tobacco products other than"),
    "parent_tobacco": ("substance", r"parents use tobacco|guardians who used any form of toba"),
    "alcohol_early":  ("substance", r"first alcohol|alcohol before age 14"),
    "alcohol":        ("substance", r"drank 1\+ days|currently drank alcohol"),
    "drunk":          ("substance", r"drunk in lifetime|really drunk"),
    "drug_early":     ("substance", r"first drugs|drugs before age 14"),
    "marijuana":      ("substance", r"marijuana 1\+ times in lifetime|ever used marijuana"),
    "amphetamine":    ("substance", r"amph"),
    # sexual behaviour
    "ever_sex":       ("sex", r"^ever had sex"),
    "sex_early":      ("sex", r"before age 14 first sex|sexual intercourse before age 14|first sexual intercourse before 14"),
    # sedentary behaviour and BMI-for-age flags (matched by variable name)
    "sitting":        ("activity", r"sitting"),
    "underweight":    ("bmi", r"__name__:qnunwtg"),
    "overweight":     ("bmi", r"__name__:qnowtg"),
    "obese":          ("bmi", r"__name__:qnobeseg"),
}
OUTCOMES = ["suic_ideation", "suic_plan", "suic_attempt", "lonely", "worry_sleep"]
# near-duplicates of the outcome that are removed from the inputs when that outcome is the target
LEAKY = {
    "suic_ideation": ["suic_plan", "suic_attempt"],
    "suic_plan": ["suic_ideation", "suic_attempt"],
    "suic_attempt": ["suic_ideation", "suic_plan"],
    "lonely": [],
    "worry_sleep": [],
}
# conditional sub-items whose labels would otherwise match an item regex
EXCLUDE = re.compile(r"^(of|among) |most often|most serious|tried to quit|others present|people smoked|"
                     r"usually drank|usually obtained|got into trouble|alcohol trouble|currently used marijuana|"
                     r"marijuana 1\+ times p 30", re.I)


def _qn_columns(labels: dict[str, str]) -> dict[str, str]:
    """Return {canonical_item: source_column} for one file.

    Only the numbered QN variables (QN6, QN24, ...) and three BMI flags are
    eligible; composite lowercase indicators (qnc1g, qnc2g, ...) are ignored.
    """
    found: dict[str, str] = {}
    for item, (_, rx) in ITEMS.items():
        if rx.startswith("__name__:"):
            name = rx.split(":", 1)[1]
            hit = next((c for c in labels if c.lower() == name), None)
            if hit:
                found[item] = hit
    for col, lab in labels.items():
        if not re.fullmatch(r"QN\d+", col, re.I) or not lab:
            continue
        lab_c = lab.strip()
        if EXCLUDE.search(lab_c):
            continue
        for item, (_, rx) in ITEMS.items():
            if item in found or rx.startswith("__name__:"):
                continue
            if re.search(rx, lab_c, re.I):
                found[item] = col
                break
    return found


def _find(labels: dict[str, str], cols: list[str], rx: str, prefer: str | None = None) -> str | None:
    if prefer and prefer in cols:
        return prefer
    for c in cols:
        if re.search(rx, labels.get(c, "") or "", re.I):
            return c
    return None


def load_one(path: Path, country: str, year: int) -> tuple[pd.DataFrame, dict]:
    """Read one GSHS public-use file (.sav, .dta or .csv with a sidecar labels .json)."""
    import pyreadstat

    suffix = path.suffix.lower()
    if suffix == ".sav":
        df, meta = pyreadstat.read_sav(str(path), apply_value_formats=False)
        labels = dict(zip(meta.column_names, meta.column_labels))
    elif suffix == ".dta":
        df, meta = pyreadstat.read_dta(str(path), apply_value_formats=False)
        labels = dict(zip(meta.column_names, meta.column_labels))
    elif suffix == ".csv":
        import json
        df = pd.read_csv(path)
        labels = json.loads(path.with_suffix(".labels.json").read_text())
    else:
        raise ValueError(f"unsupported file type: {path}")

    cols = list(df.columns)
    mapping = _qn_columns(labels)
    out = pd.DataFrame(index=df.index)
    for item in ITEMS:
        if item in mapping:
            v = pd.to_numeric(df[mapping[item]], errors="coerce")
            # QN variables: 1 = yes (risk present), 2 = no; anything else missing
            out[item] = np.where(v == 1, 1.0, np.where(v == 2, 0.0, np.nan))
        else:
            out[item] = np.nan

    age_c = _find(labels, cols, r"age", prefer="Q1")
    sex_c = _find(labels, cols, r"^sex|gender", prefer="Q2")
    out["age"] = pd.to_numeric(df[age_c], errors="coerce") if age_c else np.nan  # GSHS codes 1=<=11 ... 7=>=18
    sexv = pd.to_numeric(df[sex_c], errors="coerce") if sex_c else np.nan
    out["female"] = np.where(sexv == 2, 1.0, np.where(sexv == 1, 0.0, np.nan))
    for c, rx in (("weight", r"^weight$"), ("stratum", r"^stratum$"), ("psu", r"^psu$")):
        src = next((x for x in cols if re.match(rx, x, re.I)), None)
        out[c] = pd.to_numeric(df[src], errors="coerce") if src else np.nan
    out["country"] = country
    out["year"] = year
    out["survey"] = f"{country}_{year}"
    # make PSU ids unique across surveys
    out["psu"] = out["survey"] + "_" + out["psu"].astype("Int64").astype(str)
    report = {"file": path.name, "n": len(out), "mapped": mapping,
              "missing_items": [i for i in ITEMS if i not in mapping]}
    return out, report


def load_all(manifest: pd.DataFrame, data_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    frames, reports = [], []
    for row in manifest.itertuples():
        df, rep = load_one(data_dir / row.file, row.country, int(row.year))
        frames.append(df)
        reports.append(rep)
    return pd.concat(frames, ignore_index=True), reports


FEATURES = [i for i in ITEMS] + ["age", "female"]
