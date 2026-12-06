"""External validation of ALL frozen models (PHQ-2, Faro rule, Faro-style tree, partial sum, logistic
regression, CART, forest) on Doi and NHANES. Nothing is tuned on external data.
Frozen items / cutoffs / hyper-parameters come from final_frozen_choices.json (items are 0-based there).
Each model is fitted ONCE on the OSF TRAIN split (osf_train_idx.npy; the locked test split is never read)
and then applied unchanged to the external respondents.

Run from the project folder (needs CART.py, forest.py, external_validation.py, PHQ_data.csv,
osf_train_idx.npy, final_frozen_choices.json, doi_clean.csv, nhanes_clean.csv):
  python external_models.py --out results/external_models
Optional: --ks 2 3 6 9   --trees 200"""
import argparse, json, os, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from CART import CART
from forest import RandomForest
from external_validation import band, summary, confusion, predict_faro, SEED, BOOT

ITEMS = [f"PHQ{i}" for i in range(1, 10)]
CLS = ["minimal", "moderate", "severe"]

# ---------------- OSF train (unique patterns + respondent counts) ----------------
def load_train():
    raw = pd.read_csv("PHQ_data.csv").iloc[np.load("osf_train_idx.npy")]    # train rows only
    s = raw[ITEMS].sum(axis=1)
    raw = raw.assign(y=pd.cut(s, [-1, 9, 19, 27], labels=[0, 1, 2]).astype(int))
    pat = raw.groupby(ITEMS + ["y"]).size().reset_index(name="w")
    return pat[ITEMS].to_numpy(), pat["y"].to_numpy(), pat["w"].to_numpy().astype(float)

def tune_cutoffs(v, yt, wt, vmax):               # same rule as results.py: maximise macro-F1
    H = np.zeros((3, vmax + 1))
    for c in range(3): np.add.at(H[c], v[yt == c], wt[yt == c])
    best, arg = -1, (0, 0)
    for a in range(-1, vmax + 1):
        for b in range(a, vmax + 1):
            cells = [slice(0, a + 1), slice(a + 1, b + 1), slice(b + 1, vmax + 1)]; f = 0
            for c in range(3):
                tp = H[c][cells[c]].sum(); pp = sum(H[j][cells[c]].sum() for j in range(3)); ap = H[c].sum()
                f += (2 * tp / (pp + ap)) if (pp + ap) > 0 else 0
            if f / 3 > best: best, arg = f / 3, (a, b)
    return arg

def shares(key_train, y, w, nkeys):             # P(class | rule output) from OSF train, respondent-weighted
    T = np.zeros((nkeys, 3))
    np.add.at(T, (key_train, y), w)
    prior = T.sum(0) / T.sum()
    row = T.sum(1, keepdims=True)
    return np.where(row > 0, T / np.maximum(row, 1e-12), prior)

def faro_leaf(X):
    i2, i4, i8 = X[:, 1], X[:, 3], X[:, 7]
    return np.where(i2 < 2, np.where(i4 < 2, 0, 1), np.where(i8 < 2, 2, 3))

# ---------------- build frozen models ----------------
def cut_pred(v, a, b): return np.where(v <= a, 0, np.where(v <= b, 1, 2))

def build(Xtr, ytr, wtr, frozen, ks, trees):
    M = {}       # name -> (family, k, predict_fn(X)->labels, proba_fn(X)->n x 3)
    # Faro rule (frozen) and PHQ-2 (cutoffs tuned on OSF train, then frozen)
    P = shares(faro_leaf(Xtr), ytr, wtr, 4)
    M["Faro rule (items 2-4-8)"] = ("Faro rule", 3, predict_faro, lambda X, P=P: P[faro_leaf(X)])
    ft = CART(max_depth=2).fit(Xtr[:, [1, 3, 7]], ytr, sample_weight=wtr)
    M["Faro-style tree (depth 2, items 2-4-8)"] = ("Faro-style tree", 3,
        lambda X: ft.predict(X[:, [1, 3, 7]]), lambda X: ft.predict_proba(X[:, [1, 3, 7]]))
    a, b = tune_cutoffs(Xtr[:, [0, 1]].sum(1), ytr, wtr, 6)
    P = shares(Xtr[:, [0, 1]].sum(1), ytr, wtr, 7)
    M["PHQ-2 (items 1-2)"] = ("PHQ-2", 2, lambda X, a=a, b=b: cut_pred(X[:, [0, 1]].sum(1), a, b),
                              lambda X, P=P: P[X[:, [0, 1]].sum(1)])
    for k in ks:
        fk = frozen[str(k)]
        lab = lambda it: "-".join(str(i + 1) for i in it)
        # partial sum
        it = fk["sum"]["items"]; a, b = fk["sum"]["cutoffs"]
        P = shares(Xtr[:, it].sum(1), ytr, wtr, 3 * len(it) + 1)
        M[f"Partial sum k={k} ({lab(it)})"] = ("Partial sum", k, lambda X, it=it, a=a, b=b: cut_pred(X[:, it].sum(1), a, b),
                                               lambda X, it=it, P=P: P[X[:, it].sum(1)])
        # logistic regression
        it = fk["lr"]["items"]
        lr = LogisticRegression(max_iter=300).fit(Xtr[:, it], ytr, sample_weight=wtr)
        M[f"Logistic k={k} ({lab(it)})"] = ("Logistic", k, lambda X, lr=lr, it=it: lr.predict(X[:, it]),
                                            lambda X, lr=lr, it=it: lr.predict_proba(X[:, it]))
        # CART
        it, p = fk["cart"]["items"], fk["cart"]["params"]
        ct = CART(max_depth=p["depth"], min_weight_leaf=p["leaf"]).fit(Xtr[:, it], ytr, sample_weight=wtr)
        M[f"CART k={k} ({lab(it)})"] = ("CART", k, lambda X, ct=ct, it=it: ct.predict(X[:, it]),
                                        lambda X, ct=ct, it=it: ct.predict_proba(X[:, it]))
        # forest
        it, p = fk["forest"]["items"], fk["forest"]["params"]
        t0 = time.time()
        rf = RandomForest(trees, p["depth"], 1, p["mf"], random_state=0, min_weight_leaf=p["leaf"]).fit(Xtr[:, it], ytr, wtr)
        print(f"  forest k={k} fitted in {time.time() - t0:.0f}s")
        M[f"Forest k={k} ({lab(it)})"] = ("Forest", k, lambda X, rf=rf, it=it: rf.predict(X[:, it]),
                                          lambda X, rf=rf, it=it: rf.predict_proba(X[:, it]))
    return M

# ---------------- evaluate on one external dataset ----------------
def auc_ovr(y, P):
    out = []
    for c in range(3):
        out.append(roc_auc_score(y == c, P[:, c]) if 0 < (y == c).sum() < len(y) else np.nan)
    return out

def run(name, X, models, out):
    y = band(X.sum(1)); n = len(y); counts = np.bincount(y, minlength=3)
    print(f"\n=== {name}: n={n}, minimal/moderate/severe = {counts.tolist()}")
    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, n, n) for _ in range(BOOT)]          # respondents resampled; same draws for all models
    rows, boots, mats = [], {}, []
    for m, (fam, k, pred, proba) in models.items():
        p, P = pred(X), proba(X)
        r = summary(y, p)
        B = pd.DataFrame([summary(y[i], p[i]) for i in idx]); boots[m] = B
        for key in ["macro_f1", "f1_moderate", "qwk"]:
            r[f"{key}_lo"], r[f"{key}_hi"] = B[key].quantile([.025, .975])
        au = auc_ovr(y, P)
        r.update({"auc_minimal": au[0], "auc_moderate": au[1], "auc_severe": au[2], "auc_mean": np.nanmean(au)})
        rows.append({"dataset": name, "model": m, "family": fam, "k": k, "n": n, "n_sev": counts[2], **r})
        C = confusion(y, p)
        mats.append(pd.DataFrame(C / C.sum(1, keepdims=True), index=[f"true_{c}" for c in CLS],
                    columns=[f"pred_{c}" for c in CLS]).round(3).assign(dataset=name, model=m))
    res = pd.DataFrame(rows)
    # paired bootstrap differences (same resamples)
    def diff(a, b, label):
        d = {}
        for key in ["macro_f1", "f1_moderate"]:
            x = boots[a][key].to_numpy() - boots[b][key].to_numpy()
            pt = res.loc[res.model == a, key].iloc[0] - res.loc[res.model == b, key].iloc[0]
            d[key] = pt; d[key + "_lo"], d[key + "_hi"] = np.quantile(x, [.025, .975])
            d[key + "_sig"] = bool(d[key + "_lo"] > 0 or d[key + "_hi"] < 0)
        return {"dataset": name, "comparison": label, **d}
    names = {(r.family, r.k): r.model for r in res.itertuples()}
    D = []
    faro = names[("Faro rule", 3)]
    for k in sorted({r.k for r in res.itertuples() if r.family == "Partial sum"}):
        ps = names[("Partial sum", k)]
        D.append(diff(ps, faro, f"Partial sum k={k} - Faro rule"))
        for fam in ["Forest", "CART", "Logistic"]:
            D.append(diff(names[(fam, k)], ps, f"{fam} k={k} - Partial sum k={k}"))
        D.append(diff(names[("Forest", k)], names[("CART", k)], f"Forest k={k} - CART k={k}"))
    if ("Partial sum", 2) in names:
        D.append(diff(names[("Partial sum", 2)], names[("PHQ-2", 2)], "Partial sum k=2 - PHQ-2"))
    D = pd.DataFrame(D)
    os.makedirs(out, exist_ok=True); tag = name.lower()
    res.to_csv(f"{out}/{tag}_models_metrics.csv", index=False)
    D.to_csv(f"{out}/{tag}_models_diffs.csv", index=False)
    pd.concat(mats).to_csv(f"{out}/{tag}_models_confusion_rownorm.csv")
    print(res[["model", "macro_f1", "f1_moderate", "auc_moderate", "auc_mean", "qwk", "critical_err"]].round(3).to_string(index=False))
    print("\nPaired differences (macro-F1 / moderate F1; * = 95% CI excludes 0):")
    for r in D.itertuples():
        print(f"  {r.comparison:42s} {r.macro_f1:+.3f} [{r.macro_f1_lo:+.3f},{r.macro_f1_hi:+.3f}]{'*' if r.macro_f1_sig else ' '}   "
              f"{r.f1_moderate:+.3f} [{r.f1_moderate_lo:+.3f},{r.f1_moderate_hi:+.3f}]{'*' if r.f1_moderate_sig else ' '}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--doi", default="doi_clean.csv"); ap.add_argument("--nhanes", default="nhanes_clean.csv")
    ap.add_argument("--frozen", default="final_frozen_choices.json"); ap.add_argument("--out", default="results/external_models")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 3, 6, 9]); ap.add_argument("--trees", type=int, default=200)
    a = ap.parse_args()
    frozen = json.load(open(a.frozen))
    assert [i + 1 for i in frozen["3"]["sum"]["items"]] == [2, 4, 7], "item indexing differs from the report"
    Xtr, ytr, wtr = load_train()
    print(f"OSF train: {int(wtr.sum())} respondents, {len(ytr)} unique patterns (test split not loaded)")
    models = build(Xtr, ytr, wtr, frozen, a.ks, a.trees)
    for name, path in [("Doi", a.doi), ("NHANES", a.nhanes)]:
        X = pd.read_csv(path)[ITEMS].to_numpy().astype(int)
        run(name, X, models, a.out)
    print("\nSaved CSVs to", a.out)
