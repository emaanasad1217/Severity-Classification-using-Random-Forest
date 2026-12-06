"""NHANES 2021-2023 (file DPQ_L, adults 18+) PHQ-9 data prep: load, validate, label, summary, clean file.
EXTERNAL validation set: nothing is split or fitted on it. Same style as data.py.
Run from the project folder:  python data_nhanes.py
Input : DPQ_L.xpt        Output: nhanes_clean.csv, nhanes_summary.csv"""
import numpy as np
import pandas as pd

PATH = "DPQ_L.xpt"                  # change if the file is elsewhere
ITEMS = [f"PHQ{i}" for i in range(1, 10)]
SRC = [f"DPQ0{i}0" for i in range(1, 10)]      # DPQ010..DPQ090 (DPQ100 = difficulty, NOT an item)

# load
raw = pd.read_csv(PATH) if PATH.endswith(".csv") else pd.read_sas(PATH, format="xport")
print("rows in file:", len(raw))
assert all(c in raw.columns for c in SRC), f"missing columns: {[c for c in SRC if c not in raw.columns]}"

# validate: codes 0-3 are answers, 7 = refused, 9 = don't know, blank = missing
vals = raw[SRC].round()
print("code counts across the 9 items:", vals.stack().value_counts(dropna=False).sort_index().to_dict())
assert set(vals.stack().dropna().unique()) <= {0, 1, 2, 3, 7, 9}, "unexpected codes in DPQ items"
df = vals.replace({7: np.nan, 9: np.nan})
df.columns = ITEMS
complete = df.notna().all(axis=1)
print(f"complete rows: {int(complete.sum())}  dropped (refused / don't know / blank): {int((~complete).sum())}")
df = df[complete].astype(int)
if "SEQN" in raw.columns: df.insert(0, "SEQN", raw.loc[df.index, "SEQN"].astype(int).values)
assert df[ITEMS].isin([0, 1, 2, 3]).all().all()

# label
df["sum"] = df[ITEMS].sum(axis=1)
df["y3"] = pd.cut(df["sum"], [-1, 9, 19, 27], labels=[0, 1, 2]).astype(int)
df["y4"] = pd.cut(df["sum"], [-1, 4, 9, 19, 27], labels=[0, 1, 2, 3]).astype(int)
df["pattern_id"] = df.groupby(ITEMS).ngroup()
def lab(s): return (0 if s < 10 else 1 if s < 20 else 2)
assert [lab(s) for s in [9, 10, 19, 20]] == [0, 1, 1, 2]

# summary
summary = pd.DataFrame([{"dataset": "NHANES 2021-2023", "rows": len(df), "unique_patterns": df.pattern_id.nunique(),
                         "minimal_mild": int((df.y3 == 0).sum()), "moderate": int((df.y3 == 1).sum()),
                         "severe": int((df.y3 == 2).sum()),
                         "pct_min": round(100 * (df.y3 == 0).mean(), 1),
                         "pct_mod": round(100 * (df.y3 == 1).mean(), 1),
                         "pct_sev": round(100 * (df.y3 == 2).mean(), 1)}])
summary.to_csv("nhanes_summary.csv", index=False)
df.to_csv("nhanes_clean.csv", index=False)
print(summary.to_string(index=False))
print("expected (project report): 5455 complete rows, 86.8 / 11.8 / 1.4 %, only ~79 severe cases")
print("WARNING: severe n =", int((df.y3 == 2).sum()), "- report counts beside every NHANES metric; never quote accuracy.")
print("saved nhanes_clean.csv, nhanes_summary.csv")