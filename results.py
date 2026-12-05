"""Item-budget curve on OSF TRAIN only, using YOUR CART (CART.py) and YOUR forest (forest.py).
Rows: Majority, PHQ-2, Faro rule, Faro-style tree, scaled partial sum, logistic regression,
      CART (own, tuned), Forest (own, tuned), lookup ceiling,
      PLUS "Faro items 2-4-8" rows (partial sum, CART tuned, forest tuned) to separate item choice from model shape,
      PLUS a k=3 confusion matrix (confusion_k3.csv / confusion_k3.png).
Needs in the same folder: PHQ_data.csv, osf_train_idx.npy, CART.py, forest.py."""
import time
from itertools import combinations, product
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from CART import CART
from forest import RandomForest

# ---------------- settings (lower these first if it is too slow) ----------------
PATH, SEED, NCLS = "PHQ_data.csv", 42, 3
TOP_SUBSETS_CART = 3       # subsets (per k) that get the full CART tuning grid
TOP_SUBSETS_FOREST = 1     # subsets (per k) that get the forest tuning grid
K_LIST = range(1,10)     # e.g. [2, 3] for a quick test run
CART_GRID = {"depth": [3, 5, None], "leaf": [5, 25, 100]}                    # leaf = respondents
FOREST_GRID = {"B": [100], "depth": [None], "leaf": [5, 25], "mf": ["sqrt", "half"]}
ITEMS = [f"PHQ{i}" for i in range(1, 10)]

# ---------------- data: TRAIN rows only, collapsed to unique patterns with counts ----------------
raw = pd.read_csv(PATH)
train = raw.iloc[np.load("osf_train_idx.npy")]                 # test indices are never loaded
s = train[ITEMS].sum(axis=1)
train = train.assign(y=pd.cut(s, [-1, 9, 19, 27], labels=[0, 1, 2]).astype(int))
pat = train.groupby(ITEMS + ["y"]).size().reset_index(name="w")
X, y, w = pat[ITEMS].to_numpy(), pat["y"].to_numpy(), pat["w"].to_numpy().astype(float)
print(f"train rows {int(w.sum())}, unique patterns {len(pat)}")
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))   # patterns = groups

# ---------------- metrics ----------------
def metrics(yt, yp, wt):
    f = f1_score(yt, yp, average=None, labels=[0, 1, 2], sample_weight=wt, zero_division=0)
    d = np.abs(yt - yp)
    return {"macro_f1": f.mean(), "f1_min": f[0], "f1_mod": f[1], "f1_sev": f[2],
            "acc": np.average(yt == yp, weights=wt),
            "dist_err": np.average(d, weights=wt), "critical": np.average(d == 2, weights=wt)}
def score(oof): return metrics(y, oof, w)["macro_f1"]

# ---------------- baselines ----------------
def tune_cutoffs(v, yt, wt, vmax):
    H = np.zeros((NCLS, vmax + 1))
    for c in range(NCLS): np.add.at(H[c], v[yt == c], wt[yt == c])
    best, arg = -1, (0, 0)
    for a in range(-1, vmax + 1):
        for b in range(a, vmax + 1):
            cells = [slice(0, a + 1), slice(a + 1, b + 1), slice(b + 1, vmax + 1)]
            f = 0
            for c in range(NCLS):
                tp = H[c][cells[c]].sum(); pp = sum(H[j][cells[c]].sum() for j in range(NCLS)); ap = H[c].sum()
                f += (2 * tp / (pp + ap)) if (pp + ap) > 0 else 0
            if f / NCLS > best: best, arg = f / NCLS, (a, b)
    return arg

def cv_scaled_sum(cols):
    vmax, oof = 3 * len(cols), np.zeros(len(y), int)
    for tr, va in FOLDS:
        a, b = tune_cutoffs(X[tr][:, cols].sum(1), y[tr], w[tr], vmax)
        v = X[va][:, cols].sum(1); oof[va] = np.where(v <= a, 0, np.where(v <= b, 1, 2))
    return oof

def cv_lr(cols):
    oof = np.zeros(len(y), int)
    for tr, va in FOLDS:
        m = LogisticRegression(max_iter=300).fit(X[tr][:, cols], y[tr], sample_weight=w[tr])
        oof[va] = m.predict(X[va][:, cols])
    return oof

def faro_rule(Xp):   # Faro et al. PHQ-9 tree (items 2, 4, 8), applied unchanged
    a, b, c = Xp[:, 1], Xp[:, 3], Xp[:, 7]
    return np.where(a < 2, np.where(b < 2, 0, 1), np.where(c < 2, 1, 2))

def lookup_ceiling(cols):
    key = np.zeros(len(y), int)
    for c in cols: key = key * 4 + X[:, c]
    _, inv = np.unique(key, return_inverse=True)
    cw = np.zeros((inv.max() + 1, NCLS)); np.add.at(cw, (inv, y), w)
    return cw.argmax(1)[inv]

# ---------------- YOUR models ----------------
def cv_cart(cols, depth, leaf):
    oof = np.zeros(len(y), int)
    for tr, va in FOLDS:
        m = CART(max_depth=depth, min_weight_leaf=leaf).fit(X[tr][:, cols], y[tr], sample_weight=w[tr])
        oof[va] = m.predict(X[va][:, cols])
    return oof

def cv_forest(cols, B, depth, leaf, mf):
    oof = np.zeros(len(y), int)
    for tr, va in FOLDS:
        m = RandomForest(B, depth, 1, mf, random_state=SEED, min_weight_leaf=leaf)
        m.fit(X[tr][:, cols], y[tr], w[tr]); oof[va] = m.predict(X[va][:, cols])
    return oof

def grid(g): return [dict(zip(g, v)) for v in product(*g.values())]

# ---------------- run ----------------
rows, t0 = [], time.time()
PRED = {}                                   # k=3 out-of-fold predictions, for the confusion matrix
# rows whose items change with k now say so in their name (the "items" column gives the actual subset)
RENAME = {"Scaled partial sum": "Scaled partial sum (best items)",
          "Logistic regression": "Logistic regression (best items)",
          "CART (own, tuned)": "CART (own, tuned; best items)",
          "Forest (own, tuned)": "Forest (own, tuned; best items)",
          "Ceiling (lookup, in-sample)": "Ceiling (lookup, in-sample; best items)"}
def log(model, k, cols, yp, params=""):
    model = RENAME.get(model, model)
    if k == 3: PRED[model] = yp
    rows.append({"model": model, "k": k, "items": "-".join(str(c + 1) for c in cols),
                 "params": str(params), **metrics(y, yp, w)})

maj = np.full(len(y), np.bincount(y, weights=w).argmax())
for k in range(1, 10): log("Majority", k, [], maj)
log("PHQ-2 (items 1,2, tuned cutoffs)", 2, [0, 1], cv_scaled_sum([0, 1]))
log("Faro rule (items 2,4,8, frozen)", 3, [1, 3, 7], faro_rule(X))
log("Faro-style tree (own CART, depth 2, items 2,4,8)", 3, [1, 3, 7], cv_cart([1, 3, 7], 2, 0))

# ---- Faro's exact items (2,4,8), but with FREE models: separates "which items" from "which model shape" ----
FI = [1, 3, 7]
log("Faro items 2-4-8: scaled partial sum", 3, FI, cv_scaled_sum(FI))
_bc = None
for p in grid(CART_GRID):
    o = cv_cart(FI, p["depth"], p["leaf"]); sc = score(o)
    if _bc is None or sc > _bc[0]: _bc = (sc, p, o)
log("Faro items 2-4-8: CART (own, tuned)", 3, FI, _bc[2], _bc[1])
_bf = None
for p in grid(FOREST_GRID):
    o = cv_forest(FI, p["B"], p["depth"], p["leaf"], p["mf"]); sc = score(o)
    if _bf is None or sc > _bf[0]: _bf = (sc, p, o)
log("Faro items 2-4-8: Forest (own, tuned)", 3, FI, _bf[2], _bf[1])
print("Faro-items rows done", flush=True)

for k in K_LIST:
    subsets = [list(c) for c in combinations(range(9), k)]
    best, cart_scores = {}, []
    for cols in subsets:                       # screen every subset with cheap models
        o_sum, o_lr = cv_scaled_sum(cols), cv_lr(cols)
        o_cart = cv_cart(cols, None, 25)       # own CART, fixed screening setting
        cart_scores.append((score(o_cart), cols))
        for name, o in [("Scaled partial sum", o_sum), ("Logistic regression", o_lr)]:
            if name not in best or score(o) > best[name][0]: best[name] = (score(o), cols, o)
    for name, (_, cols, o) in best.items(): log(name, k, cols, o)

    cart_scores.sort(key=lambda t: -t[0])
    top = [c for _, c in cart_scores[:max(TOP_SUBSETS_CART, TOP_SUBSETS_FOREST)]]
    bc = None                                   # tune own CART on the top subsets
    for cols in top[:TOP_SUBSETS_CART]:
        for p in grid(CART_GRID):
            o = cv_cart(cols, p["depth"], p["leaf"]); sc = score(o)
            if bc is None or sc > bc[0]: bc = (sc, cols, p, o)
    log("CART (own, tuned)", k, bc[1], bc[3], bc[2])
    bf = None                                   # tune own forest on the top subsets
    for cols in top[:TOP_SUBSETS_FOREST]:
        for p in grid(FOREST_GRID):
            o = cv_forest(cols, p["B"], p["depth"], p["leaf"], p["mf"]); sc = score(o)
            if bf is None or sc > bf[0]: bf = (sc, cols, p, o)
    log("Forest (own, tuned)", k, bf[1], bf[3], bf[2])

    ceil = max(subsets, key=lambda c: score(lookup_ceiling(c))) if k < 9 else list(range(9))
    log("Ceiling (lookup, in-sample)", k, ceil, lookup_ceiling(ceil))
    print(f"k={k} done ({time.time() - t0:.0f}s)", flush=True)

res = pd.DataFrame(rows).round(4)
res.to_csv("curve_own.csv", index=False)
print("\nMacro-F1 by k"); print(res.pivot_table(index="model", columns="k", values="macro_f1").round(3).to_string())
print("\nModerate-class F1 by k"); print(res.pivot_table(index="model", columns="k", values="f1_mod").round(3).to_string())
print("\nChosen items / settings for CART and Forest")
print(res[res.model.isin(["CART (own, tuned; best items)", "Forest (own, tuned; best items)"])][["model", "k", "items", "params"]].to_string(index=False))

# ---------------- figure ----------------
fig, ax = plt.subplots(1, 2, figsize=(15.5, 5), sharex=True)
single = {"PHQ-2 (items 1,2, tuned cutoffs)": ("s", "k"), "Faro rule (items 2,4,8, frozen)": ("*", "tab:red"),
          "Faro-style tree (own CART, depth 2, items 2,4,8)": ("^", "tab:brown"),
          "Faro items 2-4-8: scaled partial sum": ("D", "tab:olive"), "Faro items 2-4-8: CART (own, tuned)": ("v", "tab:cyan"),
          "Faro items 2-4-8: Forest (own, tuned)": ("P", "tab:pink")}
XOFF = {"Faro items 2-4-8: scaled partial sum": 0.10, "Faro items 2-4-8: CART (own, tuned)": 0.18,
        "Faro items 2-4-8: Forest (own, tuned)": 0.26}     # small nudge so the three Faro-items markers do not hide each other
style = {"Majority": ":", "Ceiling (lookup, in-sample; best items)": "-."}
for name, d in res.groupby("model"):
    for a, col, t in [(ax[0], "macro_f1", "Macro-F1"), (ax[1], "f1_mod", "Moderate-class F1")]:
        if name in single:
            mk, c = single[name]; a.scatter(d.k + XOFF.get(name, 0), d[col], marker=mk, color=c, s=70, zorder=5, label=name, edgecolors="k", linewidths=0.5)
        else:
            a.plot(d.k, d[col], style.get(name, "-"), marker=None if name in style else "o", ms=4, label=name)
        a.set_title(t + " vs items used (OSF train, group-CV)"); a.set_xlabel("k items"); a.set_ylabel(t)
ax[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
fig.text(0.01, 0.005, "Faro-items markers are drawn slightly right of k=3 so they do not overlap.", fontsize=7)
plt.tight_layout(); plt.savefig("curve_own.png", dpi=150, bbox_inches="tight")
print("saved curve_own.csv, curve_own.png")

# ---------------- k=3 comparison + confusion matrices ----------------
K3 = ["Faro rule (items 2,4,8, frozen)", "Faro-style tree (own CART, depth 2, items 2,4,8)",
      "Faro items 2-4-8: scaled partial sum", "Faro items 2-4-8: CART (own, tuned)", "Faro items 2-4-8: Forest (own, tuned)",
      "Scaled partial sum (best items)", "CART (own, tuned; best items)", "Forest (own, tuned; best items)"]
print("\nk=3 head-to-head (macro-F1 / moderate F1 / accuracy)")
print(res[(res.k == 3) & res.model.isin(K3)][["model", "items", "macro_f1", "f1_mod", "acc"]].to_string(index=False))

def confusion(yt, yp, wt):                      # rows = true class, columns = predicted; counts are RESPONDENTS
    M = np.zeros((3, 3))
    np.add.at(M, (yt, yp), wt)
    return M

LAB = ["minimal/mild", "moderate", "severe"]
PANELS = [m for m in ["Faro rule (items 2,4,8, frozen)", "Faro items 2-4-8: CART (own, tuned)",
                       "Faro items 2-4-8: Forest (own, tuned)", "Forest (own, tuned; best items)"] if m in PRED]
if PANELS:
    out = []
    fig, axs = plt.subplots(1, len(PANELS), figsize=(4.6 * len(PANELS), 4.4))
    axs = np.atleast_1d(axs)
    for a, name in zip(axs, PANELS):
        M = confusion(y, PRED[name], w); R = M / M.sum(1, keepdims=True)      # row-normalised = sensitivity on the diagonal
        a.imshow(R, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                a.text(j, i, f"{R[i, j]:.2f}\n({int(round(M[i, j]))})", ha="center", va="center",
                       color="white" if R[i, j] > 0.55 else "black", fontsize=8)
        a.set_xticks(range(3)); a.set_xticklabels(LAB, fontsize=7); a.set_yticks(range(3)); a.set_yticklabels(LAB, fontsize=7)
        a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title(name.replace(": ", ":\n").replace(" (items 2,4,8, frozen)", "") + "\n[items " + res[(res.model == name) & (res.k == 3)]["items"].iloc[0] + "]", fontsize=8)
        for i in range(3):
            for j in range(3): out.append({"model": name, "true": LAB[i], "pred": LAB[j], "respondents": M[i, j], "row_share": R[i, j]})
    plt.suptitle("k=3 confusion matrices (OSF train, group-CV; row share and respondent count)", fontsize=9)
    plt.tight_layout(); plt.savefig("confusion_k3.png", dpi=150)
    pd.DataFrame(out).round(4).to_csv("confusion_k3.csv", index=False)
    print("saved confusion_k3.csv, confusion_k3.png")