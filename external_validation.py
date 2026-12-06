"""External validation of FROZEN rules on Doi (Japan) and NHANES 2021-2023 (DPQ_L).
Nothing is fitted here. Rules = partial-sum items/cutoffs from PROJECT_REPORT.md Section 7.7
(chosen on the OSF training split) and the published Faro et al. (2025) rule (Fig. 5, p. 9).

Usage (run from the folder that holds this script):
  python 07_external_validation.py --doi doi_clean.csv --nhanes nhanes_clean.csv --out results/external
Needs: pandas, numpy, openpyxl (for .xlsx), scikit-learn is NOT required."""
import argparse, os
import numpy as np, pandas as pd

# ---- frozen rules (items are 1-based; cutoffs = upper bound of minimal, upper bound of moderate)
PARTIAL_SUM = {2: ([4, 6], 2, 5), 3: ([2, 4, 7], 3, 7), 6: ([1, 2, 3, 5, 6, 8], 6, 13),
               9: (list(range(1, 10)), 9, 19)}
PS_NAMES = {k: f"Partial sum k={k} (items {'-'.join(map(str, v[0]))})" for k, v in PARTIAL_SUM.items()}
BOOT, SEED = 1000, 42

def band(s): return np.where(s <= 9, 0, np.where(s <= 19, 1, 2))

def predict_sum(X, items, a, b):          # X: n x 9 array of item scores
    v = X[:, [i - 1 for i in items]].sum(1)
    return np.where(v <= a, 0, np.where(v <= b, 1, 2))

def predict_faro(X):                       # Faro et al. 2025, Fig. 5 (items 2, 4, 8), unchanged
    i2, i4, i8 = X[:, 1], X[:, 3], X[:, 7]
    return np.where(i2 < 2, np.where(i4 < 2, 0, 1), np.where(i8 < 2, 1, 2))

# ---- loaders
def load_doi(path):
    if path.endswith(".csv"):
        return pd.read_csv(path)[[f"PHQ{i}" for i in range(1, 10)]].to_numpy().astype(int)
    d = pd.read_excel(path, sheet_name="DataSet")
    cols = [c for c in d.columns if str(c).strip().startswith("PHQ-9_")]
    cols = sorted(cols, key=lambda c: int(str(c).strip().split("_")[1]))
    assert len(cols) == 9, f"expected 9 PHQ-9 item columns, found {cols}"
    X = d[cols].apply(pd.to_numeric, errors="coerce")
    keep = X.notna().all(1)
    X = X[keep].to_numpy().astype(int)
    assert X.min() >= 0 and X.max() <= 3, "Doi items not in 0-3 (check coding, e.g. 1-4)"
    return X

def load_nhanes(path):
    if path.endswith(".csv"):
        return pd.read_csv(path)[[f"PHQ{i}" for i in range(1, 10)]].to_numpy().astype(int)
    d = pd.read_sas(path, format="xport")
    cols = [f"DPQ0{i}0" for i in range(1, 10)]          # DPQ010..DPQ090 (not DPQ100)
    X = d[cols].replace({7: np.nan, 9: np.nan})           # refused / don't know -> missing
    keep = X.notna().all(1)
    print(f"NHANES: {len(d)} rows, {int(keep.sum())} complete")
    return X[keep].to_numpy().astype(int)

# ---- metrics
def ovr(y, p, c):
    t, q = y == c, p == c
    tp, fp, fn, tn = (t & q).sum(), (~t & q).sum(), (t & ~q).sum(), (~t & ~q).sum()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    return sens, spec, prec, f1

def qwk(y, p):
    O = np.zeros((3, 3))
    np.add.at(O, (y, p), 1)
    W = (np.arange(3)[:, None] - np.arange(3)[None, :]) ** 2 / 4.0
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum() if (W * E).sum() else np.nan

def summary(y, p):
    r = {}
    for c, n in enumerate(["minimal", "moderate", "severe"]):
        s, sp, pr, f = ovr(y, p, c)
        r.update({f"sens_{n}": s, f"spec_{n}": sp, f"prec_{n}": pr, f"f1_{n}": f})
    r["macro_f1"] = np.nanmean([r["f1_minimal"], r["f1_moderate"], r["f1_severe"]])
    r["qwk"] = qwk(y, p)
    r["critical_err"] = np.mean(np.abs(y - p) == 2)
    # binary: moderate-or-severe vs minimal (PHQ-9 >= 10); matches Vu et al. 2025 outcome
    s, sp, pr, f = ovr((y >= 1).astype(int), (p >= 1).astype(int), 1)
    r.update({"bin_sens": s, "bin_spec": sp, "bin_prec": pr, "bin_f1": f})
    return r

def confusion(y, p):
    C = np.zeros((3, 3), int); np.add.at(C, (y, p), 1)
    return C

def evaluate(name_data, X, out):
    y = band(X.sum(1))
    counts = np.bincount(y, minlength=3)
    print(f"\n=== {name_data}: n={len(y)}  minimal/moderate/severe = {counts.tolist()} "
          f"({(counts/len(y)*100).round(1).tolist()}%)")
    models = {"Faro rule (items 2-4-8, frozen)": predict_faro(X)}
    for k, (items, a, b) in PARTIAL_SUM.items():
        models[PS_NAMES[k]] = predict_sum(X, items, a, b)
    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(BOOT)]   # resample RESPONDENTS
    rows, mats = [], []
    for m, p in models.items():
        r = summary(y, p)
        boots = pd.DataFrame([summary(y[i], p[i]) for i in idx])
        for key in ["macro_f1", "f1_moderate", "qwk", "bin_sens", "bin_spec"]:
            r[f"{key}_lo"], r[f"{key}_hi"] = boots[key].quantile([.025, .975])
        rows.append({"dataset": name_data, "model": m, "n": len(y), "n_min": counts[0],
                     "n_mod": counts[1], "n_sev": counts[2], **r})
        C = confusion(y, p)
        mats.append(pd.DataFrame(C / C.sum(1, keepdims=True), index=["true_min", "true_mod", "true_sev"],
                    columns=["pred_min", "pred_mod", "pred_sev"]).round(3).assign(dataset=name_data, model=m))
    # item 9 safety check: respondents endorsing item 9 who are called minimal/mild
    safe = []
    for m, p in models.items():
        for thr in (1, 2):
            e = X[:, 8] >= thr
            safe.append({"dataset": name_data, "model": m, "item9>=": thr, "n_item9": int(e.sum()),
                         "share_called_minimal": float((p[e] == 0).mean()) if e.any() else np.nan})
    res = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    tag = name_data.lower().replace(" ", "_")
    res.to_csv(f"{out}/{tag}_metrics.csv", index=False)
    pd.concat(mats).to_csv(f"{out}/{tag}_confusion_rownorm.csv")
    pd.DataFrame(safe).to_csv(f"{out}/{tag}_item9_check.csv", index=False)
    show = res[["model", "macro_f1", "f1_minimal", "f1_moderate", "f1_severe", "qwk", "critical_err"]]
    print(show.round(3).to_string(index=False))
    print("Counts matter: n_severe =", counts[2], "(wide intervals if small). Do NOT quote accuracy for NHANES.")
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--doi"); ap.add_argument("--nhanes"); ap.add_argument("--out", default="results/external")
    a = ap.parse_args()
    if a.doi: evaluate("Doi", load_doi(a.doi), a.out)
    if a.nhanes: evaluate("NHANES", load_nhanes(a.nhanes), a.out)
    print("\nSaved CSVs to", a.out)