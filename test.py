"""FINAL TEST on the locked 20% OSF test split. Run this ONCE.

DECISION RULE (written before the test set was opened):
  * Model: at every k the recommended model is the scaled partial sum (best nested macro-F1, simplest model).
    A more complex model is only preferred if its paired bootstrap difference is significant AND positive.
  * Headline item budgets: k=2 (beats Faro's 3 items), k=3 (Faro's budget), k=6 (smallest k with macro-F1 >= 0.90).
  * Items, cutoffs and settings are chosen on the TRAINING split only (5-fold CV), saved to frozen_choices.json,
    and only then is the test set opened. After the test run a .lock file stops accidental reruns.

Phase 1  choose items/settings on train (skipped if the frozen-choices file already exists)
Phase 2  fit frozen models on the full train split, predict the test split once, save predictions
Phase 3  metrics (respondent view and unique-pattern view), AUC, bootstrap CIs, paired differences, figures

Needs in the same folder: PHQ_data.csv, osf_train_idx.npy, osf_test_idx.npy, CART.py, forest.py
(optional: nested_results.csv, for the test-vs-nested comparison)."""
import os, json, time
from itertools import combinations, product
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from CART import CART
from forest import RandomForest

# ======================= settings =======================
PSEUDO_TEST = False        # True = DEBUG ONLY: uses part of the TRAIN split as a fake test set, never opens osf_test_idx.npy
PREFIX = "pseudo" if PSEUDO_TEST else "final"
PATH, NC, SEED, N_BOOT = "PHQ_data.csv", 3, 42, 1000
K_LIST = range(1, 10)
T_CART, T_FOREST, T_LR = 3, 1, 10
CART_GRID = {"depth": [6, None], "leaf": [1, 5, 25]}
FOREST_GRID = {"depth": [None], "leaf": [5, 25], "mf": ["sqrt", "half"]}
B_TUNE, B_FINAL = 50, 200
ITEMS = [f"PHQ{i}" for i in range(1, 10)]
ITEM_NAMES = {1: "little interest", 2: "feeling down", 3: "sleep", 4: "tired", 5: "appetite", 6: "feeling bad about self",
              7: "concentration", 8: "slow/restless", 9: "thoughts of self-harm"}
FAM = [("Scaled partial sum", "sum"), ("Logistic regression", "lr"), ("Lookup (CV)", "lookup"),
       ("CART (own, tuned)", "cart"), ("Forest (own, tuned)", "forest")]
R_MAJ, R_PHQ2, R_FARO, R_TREE = ("Majority", "PHQ-2 (items 1,2, tuned cutoffs)", "Faro rule (items 2,4,8, frozen)",
                                 "Faro-style tree (own CART, depth 2, items 2,4,8)")
FROZEN, NPZ, LOCK = f"{PREFIX}_frozen_choices.json", f"{PREFIX}_test_preds.npz", f"{PREFIX}_TEST_USED.lock"

# ======================= data =======================
raw = pd.read_csv(PATH)
def collapse(df):
    df = df.assign(y=pd.cut(df[ITEMS].sum(axis=1), [-1, 9, 19, 27], labels=[0, 1, 2]).astype(int))
    p = df.groupby(ITEMS + ["y"]).size().reset_index(name="w")
    return p[ITEMS].to_numpy(), p["y"].to_numpy(), p["w"].to_numpy().astype(float)
Xall, yall, wall = collapse(raw.iloc[np.load("osf_train_idx.npy")])        # TRAIN rows only at this point
if PSEUDO_TEST:
    a_, b_ = next(StratifiedKFold(5, shuffle=True, random_state=99).split(Xall, yall))
    Xtr, ytr, wtr = Xall[a_], yall[a_], wall[a_]; PSEUDO = (Xall[b_], yall[b_], wall[b_])
else:
    Xtr, ytr, wtr = Xall, yall, wall
def get_test():                                                            # the ONLY place the test split is read
    return PSEUDO if PSEUDO_TEST else collapse(raw.iloc[np.load("osf_test_idx.npy")])
print(f"[{PREFIX}] training rows {int(wtr.sum())}, unique patterns {len(ytr)}", flush=True)

# ======================= metrics =======================
def cm_of(yt, yp, wt):
    ok = yp >= 0; return np.bincount(yt[ok] * NC + yp[ok], weights=wt[ok], minlength=NC * NC).reshape(NC, NC)
def f1s(cm):
    tp = np.diag(cm); return 2 * tp / np.maximum(2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp), 1e-12)
def mf1(yt, yp, wt): return f1s(cm_of(yt, yp, wt)).mean()
D = np.abs(np.subtract.outer(np.arange(NC), np.arange(NC)))
def qwk(cm):
    N = cm.sum(); W = D ** 2 / (NC - 1) ** 2; E = np.outer(cm.sum(1), cm.sum(0)) / N
    return 1 - (W * cm).sum() / (W * E).sum()
def stats(cm):
    N = cm.sum(); f = f1s(cm)
    return {"macro_f1": f.mean(), "f1_min": f[0], "f1_mod": f[1], "f1_sev": f[2], "acc": np.trace(cm) / N, "qwk": qwk(cm),
            "dist_err": (D * cm).sum() / N, "critical": (cm[0, 2] + cm[2, 0]) / N}
def aucs(y, P, wt):
    if P is None: return [np.nan] * NC
    return [roc_auc_score((y == c).astype(int), P[:, c], sample_weight=wt) for c in range(NC)]

# ======================= models =======================
def tune_cutoffs(v, yt, wt, vmax):
    H = np.stack([np.bincount(v[yt == c], weights=wt[yt == c], minlength=vmax + 1) for c in range(NC)])
    C = np.concatenate([np.zeros((NC, 1)), np.cumsum(H, 1)], 1); tot = H.sum(1)
    A, B = np.meshgrid(np.arange(vmax + 2), np.arange(vmax + 2), indexing="ij")
    seg = [C[:, A], C[:, B] - C[:, A], tot[:, None, None] - C[:, B]]
    f = sum(2 * seg[c][c] / np.maximum(seg[c].sum(0) + tot[c], 1e-12) for c in range(NC)) / NC
    i = np.argmax(np.where(B >= A, f, -1)); return int(A.flat[i] - 1), int(B.flat[i] - 1)

def group_proba(ktr, kte, ya, wa):
    """Class probabilities = training class shares within each group key (unseen key -> overall shares)."""
    ks = np.unique(np.concatenate([ktr, kte]))
    tab = np.bincount(np.searchsorted(ks, ktr) * NC + ya, weights=wa, minlength=len(ks) * NC).reshape(-1, NC)
    tot = tab.sum(1, keepdims=True); prior = tab.sum(0) / tab.sum()
    return np.where(tot > 0, tab / np.maximum(tot, 1e-12), prior)[np.searchsorted(ks, kte)]

def _key(M):
    k = np.zeros(len(M), np.int64)
    for j in range(M.shape[1]): k = k * 4 + M[:, j]
    return k

def fit_pred(model, Xa, ya, wa, Xb, cols, p=None, proba=False):
    """Fit on (Xa, ya, wa) using items `cols`; return (hard predictions, class probabilities or None, info)."""
    A, Bm = Xa[:, cols], Xb[:, cols]
    if model == "sum":
        a, b = tune_cutoffs(A.sum(1), ya, wa, 3 * len(cols)); v = Bm.sum(1)
        return (np.where(v <= a, 0, np.where(v <= b, 1, 2)),
                group_proba(A.sum(1), v, ya, wa) if proba else None, {"cutoffs": [a, b]})
    if model == "lr":
        m = LogisticRegression(max_iter=300).fit(A, ya, sample_weight=wa)
        return m.predict(Bm), (m.predict_proba(Bm) if proba else None), {}
    if model == "lookup":
        ka, kb = _key(A), _key(Bm); u, inv = np.unique(ka, return_inverse=True)
        cls = np.bincount(inv * NC + ya, weights=wa, minlength=len(u) * NC).reshape(-1, NC).argmax(1)
        pos = np.clip(np.searchsorted(u, kb), 0, len(u) - 1); maj = np.bincount(ya, weights=wa, minlength=NC).argmax()
        return np.where(u[pos] == kb, cls[pos], maj), None, {}
    if model == "cart":
        m = CART(max_depth=p["depth"], min_weight_leaf=p["leaf"]).fit(A, ya, sample_weight=wa)
        return m.predict(Bm), (m.predict_proba(Bm) if proba else None), {}
    if model == "forest":
        m = RandomForest(p["B"], p["depth"], 1, p["mf"], random_state=0, min_weight_leaf=p["leaf"]).fit(A, ya, wa)
        return m.predict(Bm), (m.predict_proba(Bm) if proba else None), {}
def faro_leaf(Xp): return np.where(Xp[:, 1] < 2, np.where(Xp[:, 3] < 2, 0, 1), np.where(Xp[:, 7] < 2, 2, 3))
FARO_PRED = np.array([0, 1, 1, 2])
def grid(g): return [dict(zip(g, v)) for v in product(*g.values())]
def native(o):
    if isinstance(o, dict): return {k: native(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [native(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    return o

# ======================= PHASE 1: choose on TRAIN only =======================
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr, ytr))
def cv_score(model, cols, p=None):
    oof = np.full(len(ytr), -1)
    for a, b in FOLDS: oof[b] = fit_pred(model, Xtr[a], ytr[a], wtr[a], Xtr[b], cols, p)[0]
    return mf1(ytr, oof, wtr)

if os.path.exists(FROZEN):
    choices = json.load(open(FROZEN)); print(f"[{PREFIX}] using existing {FROZEN}", flush=True)
else:
    t0, choices = time.time(), {}
    for k in K_LIST:
        subsets = [list(c) for c in combinations(range(9), k)]
        sc_sum = np.array([cv_score("sum", c) for c in subsets]); order = np.argsort(-sc_sum, kind="stable")
        cands = [subsets[i] for i in order[:max(T_CART, T_FOREST, T_LR)]]; ch = {}
        ch["sum"] = {"items": cands[0], "params": {}, "cv_macro_f1": sc_sum[order[0]],
                     "cutoffs": fit_pred("sum", Xtr, ytr, wtr, Xtr[:1], cands[0])[2]["cutoffs"]}
        for name, m, pool in [("lr", "lr", cands[:T_LR]), ("lookup", "lookup", subsets)]:
            sc = [cv_score(m, c) for c in pool]; i = int(np.argmax(sc)); ch[name] = {"items": pool[i], "params": {}, "cv_macro_f1": sc[i]}
        for name, g, cs in [("cart", CART_GRID, cands[:T_CART]), ("forest", FOREST_GRID, cands[:T_FOREST])]:
            best = None
            for c in cs:
                for p in grid(g):
                    pp = dict(p, B=B_TUNE) if name == "forest" else p
                    s = cv_score(name, c, pp)
                    if best is None or s > best[0]: best = (s, c, p)
            ch[name] = {"items": best[1], "params": best[2], "cv_macro_f1": best[0]}
        choices[str(k)] = native(ch)
        json.dump(native(choices), open(FROZEN, "w"), indent=1)
        print(f"[{PREFIX}] choosing done for k={k} ({time.time() - t0:.0f}s)", flush=True)
    print(f"[{PREFIX}] FROZEN choices saved to {FROZEN}", flush=True)

# ======================= PHASE 2: open the test split ONCE =======================
if not os.path.exists(NPZ):
    if os.path.exists(LOCK): raise SystemExit(f"{LOCK} exists but {NPZ} is missing - refusing to reuse the test set.")
    Xte, yte, wte = get_test()
    print(f"[{PREFIX}] TEST SET OPENED: {int(wte.sum())} respondents, {len(yte)} unique patterns", flush=True)
    out = {"yte": yte, "wte": wte}
    def put(key, p, P):
        out["p::" + key] = p.astype(np.int8)
        if P is not None: out["P::" + key] = P
    maj = np.bincount(ytr, weights=wtr, minlength=NC).argmax(); prior = np.bincount(ytr, weights=wtr, minlength=NC) / wtr.sum()
    put(f"{R_MAJ}|0", np.full(len(yte), maj), np.tile(prior, (len(yte), 1)))
    p_, P_, _ = fit_pred("sum", Xtr, ytr, wtr, Xte, [0, 1], proba=True); put(f"{R_PHQ2}|2", p_, P_)
    leaf_te = faro_leaf(Xte); put(f"{R_FARO}|3", FARO_PRED[leaf_te], group_proba(faro_leaf(Xtr), leaf_te, ytr, wtr))
    p_, P_, _ = fit_pred("cart", Xtr, ytr, wtr, Xte, [1, 3, 7], {"depth": 2, "leaf": 0}, proba=True); put(f"{R_TREE}|3", p_, P_)
    for k in K_LIST:
        for name, m in FAM:
            c = choices[str(k)][m]; p = dict(c["params"], B=B_FINAL) if m == "forest" else c["params"]
            p_, P_, _ = fit_pred(m, Xtr, ytr, wtr, Xte, c["items"], p, proba=True); put(f"{name}|{k}", p_, P_)
        print(f"[{PREFIX}] test predictions for k={k} done", flush=True)
    np.savez(NPZ, **out)
    if not PSEUDO_TEST: open(LOCK, "w").write("The locked test split has been used. Do not tune anything on it.\n")
else:
    print(f"[{PREFIX}] loading saved test predictions from {NPZ} (test split NOT reopened)", flush=True)
Z = np.load(NPZ); yte, wte = Z["yte"], Z["wte"]; n = len(yte)
keys = sorted({f[3:] for f in Z.files if f.startswith("p::")}, key=lambda s: (s.split("|")[0], int(s.split("|")[1])))
pred = {k: Z["p::" + k].astype(int) for k in keys}; prob = {k: (Z["P::" + k] if "P::" + k in Z.files else None) for k in keys}
mk = lambda k: (k.split("|")[0], int(k.split("|")[1]))

# ======================= PHASE 3: analysis =======================
views = {"respondents": wte, "patterns": np.ones(n)}
code = {k: yte * NC + pred[k] for k in keys}
cmw = lambda k, wt: np.bincount(code[k], weights=wt, minlength=NC * NC).reshape(NC, NC)
fam_key = dict(FAM)
rng = np.random.default_rng(0); rows, ovr, conf, boot = [], [], [], {}
for vname, base in views.items():
    B = np.zeros((N_BOOT, len(keys), 3))
    for b in range(N_BOOT):                                   # resample unique PATTERNS
        wb = base * np.bincount(rng.integers(0, n, n), minlength=n)
        for j, k in enumerate(keys):
            cm = cmw(k, wb); f = f1s(cm); B[b, j] = (f.mean(), f[1], qwk(cm))
    boot[vname] = B
    for j, k in enumerate(keys):
        cm = cmw(k, base); model, kk = mk(k); lo, hi = np.percentile(B[:, j], [2.5, 97.5], axis=0)
        au = aucs(yte, prob[k], base)
        ch = choices.get(str(kk), {}).get(fam_key[model], {}) if model in fam_key else {}
        rows.append({"view": vname, "model": model, "k": kk, **stats(cm), "macro_lo": lo[0], "macro_hi": hi[0],
                     "mod_lo": lo[1], "mod_hi": hi[1], "qwk_lo": lo[2], "qwk_hi": hi[2], "auc_min": au[0], "auc_mod": au[1],
                     "auc_sev": au[2], "auc_macro": np.nan if np.isnan(au[0]) else float(np.mean(au)),
                     "items": "-".join(str(i + 1) for i in ch.get("items", [])), "params": str(ch.get("params", ""))})
        if vname == "respondents":
            for c, cn in enumerate(["minimal/mild", "moderate", "severe"]):
                tp = cm[c, c]; fn = cm[c].sum() - tp; fp = cm[:, c].sum() - tp; tn = cm.sum() - tp - fn - fp
                ovr.append({"model": model, "k": kk, "class": cn, "accuracy": (tp + tn) / cm.sum(), "sensitivity": tp / max(tp + fn, 1e-12),
                            "specificity": tn / max(tn + fp, 1e-12), "precision": tp / max(tp + fp, 1e-12), "f1": 2 * tp / max(2 * tp + fp + fn, 1e-12)})
            for i in range(NC):
                for jj in range(NC): conf.append({"model": model, "k": kk, "true": i, "pred": jj, "respondents": cm[i, jj], "row_share": cm[i, jj] / cm[i].sum()})
res = pd.DataFrame(rows); res.to_csv(f"{PREFIX}_test_results.csv", index=False)
pd.DataFrame(ovr).to_csv(f"{PREFIX}_test_ovr.csv", index=False); pd.DataFrame(conf).to_csv(f"{PREFIX}_test_confusion.csv", index=False)

def est(vname, model, k, col): return res[(res.view == vname) & (res.model == model) & (res.k == k)].iloc[0][col]
def diff(vname, a, b, label):
    ja, jb = keys.index(f"{a[0]}|{a[1]}"), keys.index(f"{b[0]}|{b[1]}"); d = boot[vname][:, ja] - boot[vname][:, jb]
    lo, hi = np.percentile(d, [2.5, 97.5], axis=0); out = {"view": vname, "comparison": label}
    for i, m in enumerate(["macro_f1", "f1_mod", "qwk"]):
        dd = est(vname, a[0], a[1], m) - est(vname, b[0], b[1], m)
        out.update({f"{m}_diff": dd, f"{m}_ci": f"[{lo[i]:+.3f}, {hi[i]:+.3f}]", f"{m}_sig": "yes" if lo[i] > 0 or hi[i] < 0 else "no"})
    return out
S, L, C_, F_ = "Scaled partial sum", "Logistic regression", "CART (own, tuned)", "Forest (own, tuned)"
dr = []
for vname in views:
    for k in K_LIST:
        for a, b in [(F_, S), (F_, C_), (C_, S), (L, S)]: dr.append(diff(vname, (a, k), (b, k), f"k={k}: {a} - {b}"))
    for k in (2, 3, 6):
        if k in K_LIST:
            for r in (R_FARO, R_TREE):
                if f"{r}|3" in keys: dr.append(diff(vname, (S, k), (r, 3), f"{S} k={k} - {r.split(' (')[0]} (3 items)"))
    if f"{F_}|3" in keys: dr.append(diff(vname, (F_, 3), (R_FARO, 3), f"{F_} k=3 - Faro rule"))
    if f"{S}|2" in keys: dr.append(diff(vname, (S, 2), (R_PHQ2, 2), f"{S} k=2 - PHQ-2"))
dres = pd.DataFrame(dr); dres.to_csv(f"{PREFIX}_test_diffs.csv", index=False)

# ---------- printed summary ----------
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 70)
tag = "PSEUDO-TEST (debug only, not real results)" if PSEUDO_TEST else "LOCKED TEST SET"
for vname in views:
    r = res[(res.view == vname) & res.model.isin([m for m, _ in FAM])]
    print(f"\n===== {tag}: macro-F1 by k [{vname} view] =====")
    print(r.assign(v=r.apply(lambda x: f"{x.macro_f1:.3f} [{x.macro_lo:.3f},{x.macro_hi:.3f}]", axis=1)).pivot_table(index="model", columns="k", values="v", aggfunc="first").to_string())
    print(f"\n----- moderate-class F1 by k [{vname}] -----")
    print(r.assign(v=r.apply(lambda x: f"{x.f1_mod:.3f} [{x.mod_lo:.3f},{x.mod_hi:.3f}]", axis=1)).pivot_table(index="model", columns="k", values="v", aggfunc="first").to_string())
print("\n===== Reference rows (respondent view) =====")
print(res[(res.view == "respondents") & res.model.isin([R_MAJ, R_PHQ2, R_FARO, R_TREE])][["model", "k", "macro_f1", "macro_lo", "macro_hi", "f1_mod", "acc", "qwk", "auc_macro"]].round(3).to_string(index=False))
print("\n===== Headline budgets (respondent view): macro-F1 / moderate F1 / accuracy / QWK / mean AUC =====")
print(res[(res.view == "respondents") & res.k.isin([2, 3, 6]) & res.model.isin([m for m, _ in FAM])][["model", "k", "items", "macro_f1", "f1_mod", "acc", "qwk", "auc_macro"]].round(3).to_string(index=False))
print("\n===== One-vs-rest AUC at k=3 (min / moderate / severe) =====")
print(res[(res.view == "respondents") & (res.k == 3)][["model", "auc_min", "auc_mod", "auc_sev", "auc_macro"]].round(3).to_string(index=False))
print("\n===== Paired bootstrap differences (respondent view), key rows =====")
kd = dres[(dres.view == "respondents") & (dres.comparison.str.contains("Faro|PHQ-2") | dres.comparison.str.contains("k=(?:3|6|9):"))]
print(kd[["comparison", "macro_f1_diff", "macro_f1_ci", "macro_f1_sig", "f1_mod_diff", "f1_mod_ci", "f1_mod_sig"]].round(3).to_string(index=False))
if os.path.exists("nested_results.csv"):
    try:
        nr = pd.read_csv("nested_results.csv"); nr = nr[nr["mode"].isin(["own", "ref"])].copy()
        nr["model"] = nr.model.replace({"CART (own)": C_, "Forest (own)": F_, "Lookup table (CV)": "Lookup (CV)"})
        cmp_ = res[res.view == "respondents"].merge(nr[["model", "k", "macro_f1"]], on=["model", "k"], suffixes=("_test", "_nested"))
        cmp_["test_minus_nested"] = cmp_.macro_f1_test - cmp_.macro_f1_nested
        print("\n===== Test vs nested-CV macro-F1 (a gap within about +/-0.02 supports the honest-evaluation story) =====")
        print(cmp_.pivot_table(index="model", columns="k", values="test_minus_nested").round(3).to_string())
    except Exception as e: print("(nested comparison skipped:", e, ")")
print("\n===== SCORING CARDS (from frozen choices; training data only) =====")
for k in (2, 3, 6):
    if str(k) in choices:
        c = choices[str(k)]["sum"]; a, b = c["cutoffs"]; its = ", ".join(f"item {i + 1} ({ITEM_NAMES[i + 1]})" for i in c["items"])
        print(f"k={k}: add {its}. Total 0-{a}: minimal/mild; {a + 1}-{b}: moderate; {b + 1}-{3 * k}: severe.")
print("Note: severity band only, not a diagnosis; item 9 (thoughts of self-harm) must still be asked directly.")

# ---------- figures ----------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
for a, col, lo, hi, t in [(ax[0], "macro_f1", "macro_lo", "macro_hi", "Macro-F1"), (ax[1], "f1_mod", "mod_lo", "mod_hi", "Moderate-class F1")]:
    for m, _ in FAM:
        d = res[(res.view == "respondents") & (res.model == m)].sort_values("k")
        if len(d): a.plot(d.k, d[col], marker="o", ms=4, label=m); a.fill_between(d.k, d[lo], d[hi], alpha=0.12)
    for m, mkr, c in [(R_PHQ2, "s", "k"), (R_FARO, "*", "tab:red"), (R_TREE, "^", "tab:brown")]:
        d = res[(res.view == "respondents") & (res.model == m)]
        if len(d): a.errorbar(d.k, d[col], yerr=[d[col] - d[lo], d[hi] - d[col]], fmt=mkr, color=c, ms=8, capsize=3, label=m)
    a.set_title(f"{t} vs items used ({tag})", fontsize=9); a.set_xlabel("k items"); a.set_ylabel(t)
ax[1].legend(fontsize=6.5); plt.tight_layout(); plt.savefig(f"{PREFIX}_test_curve.png", dpi=150); plt.close()
show = [(R_FARO, 3, "Faro rule (2-4-8)"), (S, 3, "Partial sum, k=3"), (F_, 3, "Forest, k=3"), (S, 6, "Partial sum, k=6")]
show = [s for s in show if f"{s[0]}|{s[1]}" in keys]
fig, axs = plt.subplots(1, len(show), figsize=(4.6 * len(show), 4.4))
for a, (m, k, t) in zip(np.atleast_1d(axs), show):
    cm = cmw(f"{m}|{k}", wte); sh = cm / cm.sum(1, keepdims=True); a.imshow(sh, cmap="Blues", vmin=0, vmax=1)
    for i in range(NC):
        for j in range(NC): a.text(j, i, f"{sh[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=8, color="white" if sh[i, j] > 0.5 else "black")
    a.set_xticks(range(NC)); a.set_yticks(range(NC)); a.set_xticklabels(["min", "mod", "sev"]); a.set_yticklabels(["min", "mod", "sev"])
    a.set_title(t, fontsize=9); a.set_xlabel("predicted"); a.set_ylabel("true")
plt.suptitle(f"Confusion matrices ({tag}; row share and respondents)", fontsize=10); plt.tight_layout(); plt.savefig(f"{PREFIX}_test_confusion.png", dpi=150); plt.close()
print(f"\nsaved: {PREFIX}_test_results.csv {PREFIX}_test_ovr.csv {PREFIX}_test_confusion.csv {PREFIX}_test_diffs.csv "
      f"{PREFIX}_test_curve.png {PREFIX}_test_confusion.png {FROZEN} {NPZ}", flush=True)