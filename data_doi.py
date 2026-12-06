"""Doi et al. (Japan, PLOS ONE 2018) PHQ-9 data prep: load, validate, label, summary, clean file.
EXTERNAL validation set: nothing is split or fitted on it. Same style as data.py.
Run from the project folder:  python data_doi.py
Input : pone_0199235_s001.xlsx (sheet 'DataSet')   Output: doi_clean.csv, doi_summary.csv"""
import numpy as np
import pandas as pd

PATH = "pone.0199235.s001.xlsx"     # change if the file is elsewhere
SHEET = "DataSet"
ITEMS = [f"PHQ{i}" for i in range(1, 10)]

# load
raw = pd.read_excel(PATH, sheet_name=SHEET)
print("columns in file:", list(raw.columns))
src = [f"PHQ-9_{i}" for i in range(1, 10)]
missing = [c for c in src if c not in raw.columns]
assert not missing, f"item columns not found: {missing}. Edit `src` above to match the printed column names."
extras = [c for c in raw.columns if c not in src]          # e.g. diagnosis flags: descriptive use only

# validate + label
df = raw[src].apply(pd.to_numeric, errors="coerce")
df.columns = ITEMS
n_raw = len(df)
complete = df.notna().all(axis=1)
print(f"rows: {n_raw}, dropped for missing items: {int((~complete).sum())}")
df = df[complete].astype(int)
assert df[ITEMS].isin([0, 1, 2, 3]).all().all(), "item out of range 0-3 (check coding, e.g. 1-4 instead of 0-3)"
df["sum"] = df[ITEMS].sum(axis=1)
df["y3"] = pd.cut(df["sum"], [-1, 9, 19, 27], labels=[0, 1, 2]).astype(int)
df["y4"] = pd.cut(df["sum"], [-1, 4, 9, 19, 27], labels=[0, 1, 2, 3]).astype(int)
df["pattern_id"] = df.groupby(ITEMS).ngroup()
for c in extras:                                            # keep other columns for descriptive subgroups
    df[f"x_{c}"] = raw.loc[df.index, c].values

# label boundary check
def lab(s): return (0 if s < 10 else 1 if s < 20 else 2)
assert [lab(s) for s in [9, 10, 19, 20]] == [0, 1, 1, 2]

# summary
n = len(df)
summary = pd.DataFrame([{"dataset": "Doi", "rows": n, "unique_patterns": df.pattern_id.nunique(),
                         "minimal_mild": int((df.y3 == 0).sum()), "moderate": int((df.y3 == 1).sum()),
                         "severe": int((df.y3 == 2).sum()),
                         "pct_min": round(100 * (df.y3 == 0).mean(), 1),
                         "pct_mod": round(100 * (df.y3 == 1).mean(), 1),
                         "pct_sev": round(100 * (df.y3 == 2).mean(), 1)}])
summary.to_csv("doi_summary.csv", index=False)
df.to_csv("doi_clean.csv", index=False)
print(summary.to_string(index=False))
print("expected (project report): 2830 rows, 1656 unique patterns, 52.2 / 32.4 / 15.4 %")
print("item 9 > 0:", round(100 * (df.PHQ9 > 0).mean(), 1), "%")
print("saved doi_clean.csv, doi_summary.csv")