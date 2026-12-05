"""OSF PHQ-9 data prep: load, validate, label, group-aware 80/20 split, summary, checks."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PATH = "PHQ_data.csv"          # change if the file is elsewhere
SEED = 42
ITEMS = [f"PHQ{i}" for i in range(1, 10)]
NAMES4 = {"No": 0, "Mild": 1, "Moderate or moderately severe": 2, "Severe": 3}

# load + validate + label 
df = pd.read_csv(PATH)
assert df[ITEMS].isin([0, 1, 2, 3]).all().all(), "item out of range"
assert not df[ITEMS].isna().any().any(), "missing item"
df["sum"] = df[ITEMS].sum(axis=1)
df["y3"] = pd.cut(df["sum"], [-1, 9, 19, 27], labels=[0, 1, 2]).astype(int)
df["y4"] = pd.cut(df["sum"], [-1, 4, 9, 19, 27], labels=[0, 1, 2, 3]).astype(int)
assert (df["PHQ_9_Qua"].map(NAMES4) == df["y4"]).all(), "label/sum mismatch"
df["pattern_id"] = df.groupby(ITEMS).ngroup()      # identical responses share an id

# group-aware stratified 80/20 split
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
tr, te = next(sgkf.split(df, df["y3"], groups=df["pattern_id"]))
assert set(df.pattern_id.iloc[tr]).isdisjoint(set(df.pattern_id.iloc[te])), "LEAKAGE"
np.save("osf_train_idx.npy", np.sort(tr))
np.save("osf_test_idx.npy", np.sort(te))     # locked: do not use until final evaluation

#label boundary check
def lab(s): return (0 if s < 10 else 1 if s < 20 else 2)
assert [lab(s) for s in [9, 10, 19, 20]] == [0, 1, 1, 2]

#summary table
rows = []
for name, d in [("all", df), ("train", df.iloc[tr]), ("test", df.iloc[te])]:
    rows.append({"split": name, "rows": len(d), "unique_patterns": d.pattern_id.nunique(),
                 "minimal_mild": (d.y3 == 0).sum(), "moderate": (d.y3 == 1).sum(),
                 "severe": (d.y3 == 2).sum()})
summary = pd.DataFrame(rows)
summary.to_csv("osf_summary.csv", index=False)
print(summary.to_string(index=False))
print("pattern overlap train/test: 0 (asserted)")

# training data
train = df.iloc[np.sort(tr)].reset_index(drop=True)   # use ONLY this while developing