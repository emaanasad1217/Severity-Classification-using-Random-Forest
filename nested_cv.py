"""Nested CV for the PHQ-9 item-budget study.  Uses OSF TRAIN patterns only: osf_test_idx.npy is never opened.

WHY NESTED CV
  results.py picks the best item subset and the best settings on the same folds that score them, so the winner's
  score carries some luck.  Here every outer fold is scored ONCE, by a model whose items and settings were chosen
  using only the other outer folds (the "inner" CV).

HOW IT WORKS (for each k = number of items, and each of the 5 outer folds)
  This repeats the selection procedure of results.py, but inside the fold, using inner-CV scores:
  1. Screen EVERY item subset with cheap models: scaled partial sum, logistic regression, lookup table and a CART
     (depth None, leaf 25 respondents).  Cutoffs / fits happen inside the inner folds.
  2. own mode  : partial sum, logistic regression and lookup each take their own best subset.
                 CART is tuned (grid) on the top n_cart subsets ranked by the screening CART;
                 the forest is tuned (grid) on the top n_forest subsets ranked the same way.
     same mode : every model uses ONE subset - the best by the partial-sum screening - and only tunes its own settings,
                 so a model effect is not mixed with a subset effect.
  3. Refit the winner on the whole outer-training part and predict the held-out outer fold.  Scored once.
  Reference rows (no selection): Majority, PHQ-2 (items 1,2, cutoffs tuned), Faro rule (frozen), Faro-style tree.

OUTPUTS  (in nested_<preset>/)
  nested_results.csv    metrics per model/mode/k with 95% bootstrap CIs (patterns resampled)
  nested_diffs.csv      paired bootstrap differences between models
  nested_ovr.csv        one-vs-rest accuracy / sensitivity / specificity / precision / F1 per class
  nested_confusion.csv  confusion matrices (respondent counts)
  nested_choices.csv    items + settings chosen in each outer fold, inner score vs outer score (optimism)
  nested_stability.csv  how consistently the same subset is chosen across the 5 outer folds
  nested_curve_own.png, nested_curve_same.png

USAGE
  python nested_cv.py --selftest                       # unit checks, ~10 s
  python nested_cv.py --preset smoke --k 1 2 3         # quick check that everything runs
  python nested_cv.py --preset full --jobs 4           # the real run; safe to stop and re-run, it resumes
  python nested_cv.py --preset full --report-only      # rebuild CSVs/plots from saved checkpoints
Needs in the same folder: PHQ_data.csv, osf_train_idx.npy, CART.py, forest.py  (and curve_own.csv for the comparison).

NOTES / CAVEATS
  * Bootstrap CIs resample the evaluation patterns, so they show sampling noise in the scores.  They do not include
    the variability of the selection step; look at the spread of outer-fold scores in nested_choices.csv for that.
  * Lookup table: patterns never seen in the training part fall back to the training-part majority class.
  * inner_macro_f1 is measured with a smaller training part than outer_macro_f1, so "inner - outer" is a rough
    optimism indicator, not an exact one.  The cleanest check is nested vs the non-nested curve_own.csv.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")       # avoid BLAS oversubscription when --jobs > 1
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import pickle
import sys
import time
import warnings
from itertools import combinations, product

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from CART import CART
from forest import RandomForest

warnings.filterwarnings("ignore")

PATH, TRAIN_IDX, SEED, NCLS = "PHQ_data.csv", "osf_train_idx.npy", 42, 3
ITEMS = [f"PHQ{i}" for i in range(1, 10)]
CLASS_NAMES = ["minimal/mild", "moderate", "severe"]
N_OUTER = 5                                   # same outer folds as results.py (StratifiedKFold(5, seed 42))

# ---- presets: edit these to trade speed for thoroughness ----
PRESETS = {
    "smoke": dict(inner_folds=3, boot=200, n_cart=2, n_forest=1,
                  cart_grid={"depth": [3, None], "leaf": [25]},
                  forest_grid={"leaf": [25], "mf": ["sqrt"]}, forest_B_tune=20, forest_B_final=30),
    "medium": dict(inner_folds=3, boot=1000, n_cart=3, n_forest=1,
                   cart_grid={"depth": [2, 3, 4, 5, 8, None], "leaf": [1, 5, 25, 100]},
                   forest_grid={"leaf": [5, 25], "mf": ["sqrt", "all"]}, forest_B_tune=30, forest_B_final=100),
    "full":  dict(inner_folds=3, boot=1000, n_cart=3, n_forest=1,
                  cart_grid={"depth": [2, 3, 4, 5, 8, None], "leaf": [1, 5, 25, 100]},
                  forest_grid={"leaf": [1, 5, 25], "mf": ["sqrt", "half", "all"]},
                  forest_B_tune=50, forest_B_final=200),
}

MODELS = ["Scaled partial sum", "Logistic regression", "Lookup (CV)", "CART (own, tuned)", "Forest (own, tuned)"]
REFS = {"Majority": ("Majority", 0),
        "PHQ-2": ("PHQ-2 (items 1,2, tuned cutoffs)", 2),
        "Faro rule": ("Faro rule (items 2,4,8, frozen)", 3),
        "Faro-style tree": ("Faro-style tree (own CART, depth 2, items 2,4,8)", 3)}
METRICS_CI = ["macro_f1", "f1_mod", "qwk"]
SCREEN_CART = (None, 25)                     # depth, leaf (respondents) of the screening CART, as in results.py


# =============================== metrics ===============================
def conf_matrix(y, p, w):
    """conf[true, pred], weighted by respondents."""
    return np.bincount(y * NCLS + p, weights=w, minlength=NCLS * NCLS).reshape(NCLS, NCLS)


def metrics_from_conf(conf):
    """Works on one 3x3 matrix or a stack (B,3,3).  F1 = 2TP/(row+col) = 2TP/(2TP+FP+FN)."""
    conf = np.asarray(conf, float)
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    row, col, tot = conf.sum(-1), conf.sum(-2), conf.sum((-1, -2))
    den = row + col
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    idx = np.arange(NCLS)
    dist = np.abs(idx[:, None] - idx[None, :])
    qw = dist ** 2 / (NCLS - 1) ** 2
    exp = row[..., :, None] * col[..., None, :] / tot[..., None, None]
    d = (qw * exp).sum((-1, -2))
    qwk = np.where(d > 0, 1 - (qw * conf).sum((-1, -2)) / np.where(d > 0, d, 1), 0.0)
    return {"macro_f1": f1.mean(-1), "f1_min": f1[..., 0], "f1_mod": f1[..., 1], "f1_sev": f1[..., 2],
            "acc": tp.sum(-1) / tot, "qwk": qwk, "dist_err": (dist * conf).sum((-1, -2)) / tot,
            "critical": (conf[..., 0, 2] + conf[..., 2, 0]) / tot}


def macro_f1(y, p, w):
    conf = conf_matrix(y, p, w)
    tp, den = np.diag(conf), conf.sum(0) + conf.sum(1)
    return float(np.mean(np.divide(2 * tp, den, out=np.zeros(NCLS), where=den > 0)))


def ovr_rows(conf):
    tot, rows = conf.sum(), []
    for c in range(NCLS):
        tp = conf[c, c]; fn = conf[c].sum() - tp; fp = conf[:, c].sum() - tp; tn = tot - tp - fn - fp
        sd = lambda a, b: a / b if b > 0 else np.nan
        rows.append({"class": CLASS_NAMES[c], "accuracy": (tp + tn) / tot, "sensitivity": sd(tp, tp + fn),
                     "specificity": sd(tn, tn + fp), "precision": sd(tp, tp + fp), "f1": sd(2 * tp, 2 * tp + fp + fn)})
    return rows


# =============================== simple models ===============================
def tune_cutoffs(v, yt, wt, vmax):
    """Best (a, b): v<=a -> 0, a<v<=b -> 1, v>b -> 2, by weighted macro-F1.  Vectorised version of the loop in
    results.py with the same tie-breaking (first best in a, b order); checked by --selftest."""
    V = vmax + 1
    H = np.stack([np.bincount(v[yt == c], weights=wt[yt == c], minlength=V) for c in range(NCLS)])
    S = np.concatenate([np.zeros((NCLS, 1)), np.cumsum(H, 1)], 1)          # S[c, j] = weight of class c with sum < j
    i, j = np.meshgrid(np.arange(V + 1), np.arange(V + 1), indexing="ij")   # i = a+1, j = b+1
    cells = [(np.zeros_like(i), i), (i, j), (j, np.full_like(i, V))]
    f = np.zeros(i.shape)
    for c, (lo, hi) in enumerate(cells):
        tp = S[c][hi] - S[c][lo]
        pp = S[:, hi].sum(0) - S[:, lo].sum(0)
        den = pp + S[c, -1]
        f += np.divide(2 * tp, den, out=np.zeros(i.shape), where=den > 0)
    f = np.where(j >= i, f / NCLS, -1.0)
    ia, jb = np.unravel_index(np.argmax(f), f.shape)
    return int(ia) - 1, int(jb) - 1


def sum_cut(v, a, b):
    return np.where(v <= a, 0, np.where(v <= b, 1, 2))


def faro_rule(Xp):                       # Faro et al. PHQ-9 tree (items 2, 4, 8), applied unchanged
    a, b, c = Xp[:, 1], Xp[:, 3], Xp[:, 7]
    return np.where(a < 2, np.where(b < 2, 0, 1), np.where(c < 2, 1, 2))


def _key(X, cols):
    key = np.zeros(len(X), int)
    for c in cols:
        key = key * 4 + X[:, c]
    return key


# model factories: each returns f(Xa, ya, wa, Xb) -> predictions for Xb
def make_sum(cols):
    def f(Xa, ya, wa, Xb):
        a, b = tune_cutoffs(Xa[:, cols].sum(1), ya, wa, 3 * len(cols))
        return sum_cut(Xb[:, cols].sum(1), a, b)
    return f


def make_lr(cols):
    def f(Xa, ya, wa, Xb):
        return LogisticRegression(max_iter=300).fit(Xa[:, cols], ya, sample_weight=wa).predict(Xb[:, cols])
    return f


def make_lookup(cols):
    def f(Xa, ya, wa, Xb):
        ka, kb, nk = _key(Xa, cols), _key(Xb, cols), 4 ** len(cols)
        cw = np.bincount(ka * NCLS + ya, weights=wa, minlength=nk * NCLS).reshape(nk, NCLS)
        seen = cw.sum(1) > 0
        fallback = np.bincount(ya, weights=wa, minlength=NCLS).argmax()
        return np.where(seen[kb], cw.argmax(1)[kb], fallback)
    return f


def make_cart(cols, depth, leaf):
    def f(Xa, ya, wa, Xb):
        return CART(max_depth=depth, min_weight_leaf=leaf).fit(Xa[:, cols], ya, sample_weight=wa).predict(Xb[:, cols])
    return f


def make_forest(cols, B, leaf, mf, seed):
    def f(Xa, ya, wa, Xb):
        m = RandomForest(B, None, 1, mf, random_state=seed, min_weight_leaf=leaf)
        return m.fit(Xa[:, cols], ya, wa).predict(Xb[:, cols])
    return f


def inner_oof(fn, X, y, w, folds):
    oof = np.zeros(len(y), int)
    for tr, va in folds:
        oof[va] = fn(X[tr], y[tr], w[tr], X[va])
    return oof


def grid(g):
    return [dict(zip(g, v)) for v in product(*g.values())]


def items_str(cols):
    return "-".join(str(c + 1) for c in cols)


# =============================== one task = one (k, outer fold) ===============================
def best_of(cands):
    """cands: list of (score, cols, params, factory).  First maximum wins (same tie rule as results.py)."""
    best = None
    for c in cands:
        if best is None or c[0] > best[0]:
            best = c
    return best


def run_task(k, fold, X, y, w, tr, va, cfg, ckpt_dir):
    t0 = time.time()
    Xtr, ytr, wtr, Xva = X[tr], y[tr], w[tr], X[va]
    assert len(np.unique(ytr)) == NCLS, "outer training part is missing a class"
    inner = list(StratifiedKFold(cfg["inner_folds"], shuffle=True,
                                 random_state=cfg["seed"] + 1000 * k + fold).split(Xtr, ytr))

    def inner_score(fn):
        return macro_f1(ytr, inner_oof(fn, Xtr, ytr, wtr, inner), wtr)

    # 1) screen every subset with the cheap models (all scored by inner CV on the outer-training part)
    subsets = [list(c) for c in combinations(range(9), k)]
    s_sum = np.array([inner_score(make_sum(c)) for c in subsets])
    s_lr = np.array([inner_score(make_lr(c)) for c in subsets])
    s_lu = np.array([inner_score(make_lookup(c)) for c in subsets])
    s_cart = np.array([inner_score(make_cart(c, *SCREEN_CART)) for c in subsets])
    i_sum = int(np.argmax(s_sum))
    same_cols = subsets[i_sum]                                    # the one subset used in 'same' mode
    cart_rank = np.argsort(-s_cart, kind="stable")

    out = {}

    def put(model, mode, cols, params, inner_score_, fn):
        out[(model, mode)] = {"pred": fn(Xtr, ytr, wtr, Xva), "items": list(cols),
                              "params": params, "inner": float(inner_score_)}

    # partial sum: own best subset; 'same' mode defines the shared subset, so it is identical
    a, b = tune_cutoffs(Xtr[:, same_cols].sum(1), ytr, wtr, 3 * k)
    for mode in ("own", "same"):
        put("Scaled partial sum", mode, same_cols, f"cut<={a},<={b}", s_sum[i_sum], make_sum(same_cols))

    # logistic regression and lookup table: no settings to tune, only the subset
    for model, s, maker in [("Logistic regression", s_lr, make_lr), ("Lookup (CV)", s_lu, make_lookup)]:
        i_own = int(np.argmax(s))
        put(model, "own", subsets[i_own], "-", s[i_own], maker(subsets[i_own]))
        put(model, "same", same_cols, "-", s[i_sum], maker(same_cols))

    # CART: grid on the top subsets (own) / on the shared subset (same)
    cart_cache = {}

    def cart_cands(cols):
        key = tuple(cols)
        if key not in cart_cache:
            cart_cache[key] = []
            for p in grid(cfg["cart_grid"]):
                fn = make_cart(cols, p["depth"], p["leaf"])
                cart_cache[key].append((inner_score(fn), cols, f"depth={p['depth']},leaf={p['leaf']}", fn))
        return cart_cache[key]

    own = best_of([c for i in cart_rank[:cfg["n_cart"]] for c in cart_cands(subsets[i])])
    same = best_of(cart_cands(same_cols))
    for mode, pick in (("own", own), ("same", same)):
        put("CART (own, tuned)", mode, pick[1], pick[2], pick[0], pick[3])

    # forest: tune with B_tune trees on the top subsets (own) / shared subset (same), refit winner with B_final trees
    fseed, forest_cache = cfg["seed"] + 7, {}

    def forest_cands(cols):
        key = tuple(cols)
        if key not in forest_cache:
            forest_cache[key] = []
            for p in grid(cfg["forest_grid"]):
                fn = make_forest(cols, cfg["forest_B_tune"], p["leaf"], p["mf"], fseed)
                forest_cache[key].append((inner_score(fn), cols, (p["leaf"], p["mf"]), None))
        return forest_cache[key]

    own = best_of([c for i in cart_rank[:cfg["n_forest"]] for c in forest_cands(subsets[i])])
    same = best_of(forest_cands(same_cols))
    for mode, pick in (("own", own), ("same", same)):
        leaf, mf = pick[2]
        fn = make_forest(pick[1], cfg["forest_B_final"], leaf, mf, fseed + 1)
        put("Forest (own, tuned)", mode, pick[1], f"leaf={leaf},mf={mf},B={cfg['forest_B_final']}", pick[0], fn)

    res = {"k": k, "fold": fold, "va": va, "out": out, "seconds": time.time() - t0}
    save_ckpt(ckpt_dir, f"k{k}_f{fold}.pkl", res)
    return k, fold, res["seconds"]


def run_ref_task(fold, X, y, w, tr, va, cfg, ckpt_dir):
    t0 = time.time()
    Xtr, ytr, wtr, Xva = X[tr], y[tr], w[tr], X[va]
    out = {"Majority": np.full(len(va), np.bincount(ytr, weights=wtr).argmax()),
           "PHQ-2": make_sum([0, 1])(Xtr, ytr, wtr, Xva),
           "Faro rule": faro_rule(Xva),
           "Faro-style tree": make_cart([1, 3, 7], 2, 0)(Xtr, ytr, wtr, Xva)}
    save_ckpt(ckpt_dir, f"ref_f{fold}.pkl", {"fold": fold, "va": va, "out": out})
    return "ref", fold, time.time() - t0


def save_ckpt(d, name, obj):
    tmp = os.path.join(d, name + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    os.replace(tmp, os.path.join(d, name))


def load_ckpt(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as fh:
        return pickle.load(fh)


# =============================== data ===============================
def load_train():
    """TRAIN rows only, collapsed to unique response patterns with counts (same as results.py)."""
    for f in (PATH, TRAIN_IDX):
        if not os.path.exists(f):
            sys.exit(f"missing {f} - run this from the project folder (data.py creates the split files)")
    raw = pd.read_csv(PATH)
    train = raw.iloc[np.load(TRAIN_IDX)]                       # test indices are never loaded
    s = train[ITEMS].sum(axis=1)
    train = train.assign(y=pd.cut(s, [-1, 9, 19, 27], labels=[0, 1, 2]).astype(int))
    pat = train.groupby(ITEMS + ["y"]).size().reset_index(name="w")
    return pat[ITEMS].to_numpy(), pat["y"].to_numpy(), pat["w"].to_numpy().astype(float)


# =============================== assembling results ===============================
def assemble(ckpt_dir, ks, y, w, folds):
    n = len(y)
    entries, choices, skipped = {}, [], []
    refs = [load_ckpt(ckpt_dir, f"ref_f{f}.pkl") for f in range(N_OUTER)]
    if all(r is not None for r in refs):
        for short, (name, kk) in REFS.items():
            p = np.zeros(n, int)
            for r in refs:
                p[r["va"]] = r["out"][short]
            entries[(name, "ref", kk)] = p
    else:
        print("reference rows incomplete -> skipped (run again without --k to finish them)")
    for k in ks:
        res = [load_ckpt(ckpt_dir, f"k{k}_f{f}.pkl") for f in range(N_OUTER)]
        if any(r is None for r in res):
            skipped.append(k)
            continue
        for key in res[0]["out"]:
            p = np.zeros(n, int)
            for r in res:
                p[r["va"]] = r["out"][key]["pred"]
            entries[(key[0], key[1], k)] = p
            for r in res:
                o, va = r["out"][key], r["va"]
                choices.append({"k": k, "fold": r["fold"], "model": key[0], "mode": key[1],
                                "items": items_str(o["items"]), "params": o["params"], "inner_macro_f1": o["inner"],
                                "outer_macro_f1": macro_f1(y[va], o["pred"], w[va])})
    return entries, pd.DataFrame(choices), skipped


def bootstrap(entries, y, w, B, seed, chunk=100):
    """Same resamples for every entry (so differences are paired).  Resamples PATTERNS, not respondents."""
    n, rng, keys = len(y), np.random.default_rng(seed), list(entries)
    acc = {key: [] for key in keys}
    ar = np.arange(n)
    for s in range(0, B, chunk):
        m = min(chunk, B - s)
        MW = rng.multinomial(n, np.full(n, 1.0 / n), size=m).astype(float) * w        # (m, n)
        for key in keys:
            oh = np.zeros((n, NCLS * NCLS))
            oh[ar, y * NCLS + entries[key]] = 1.0
            acc[key].append(metrics_from_conf((MW @ oh).reshape(m, NCLS, NCLS)))
    return {key: {mt: np.concatenate([c[mt] for c in acc[key]]) for mt in acc[key][0]} for key in keys}


def ci(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)), float(np.std(a, ddof=1))


def build_tables(entries, choices, boot, y, w):
    res_rows, ovr_rows_, conf_rows, stab_rows = [], [], [], []
    modal = {}
    if len(choices):
        for (model, mode, k), g in choices.groupby(["model", "mode", "k"]):
            vc = g["items"].value_counts()
            modal[(model, mode, k)] = (vc.index[0], int(vc.iloc[0]))
            sets = [set(s.split("-")) for s in g["items"]]
            jac = [len(a & b) / len(a | b) for a, b in combinations(sets, 2)]
            stab_rows.append({"model": model, "mode": mode, "k": k, "modal_items": vc.index[0],
                              "folds_choosing_modal": int(vc.iloc[0]), "mean_pairwise_jaccard": float(np.mean(jac))})
    for key, p in entries.items():
        model, mode, k = key
        conf = conf_matrix(y, p, w)
        pt = {mt: float(v) for mt, v in metrics_from_conf(conf).items()}
        row = {"model": model, "mode": mode, "k": k, **pt}
        for mt in METRICS_CI:
            lo, hi, se = ci(boot[key][mt])
            row.update({f"{mt}_lo": lo, f"{mt}_hi": hi, f"{mt}_se": se})
        if key in modal:
            row["modal_items"], row["folds_choosing_modal"] = modal[key]
        res_rows.append(row)
        for r in ovr_rows(conf):
            ovr_rows_.append({"model": model, "mode": mode, "k": k, **r})
        for t in range(NCLS):
            for q in range(NCLS):
                conf_rows.append({"model": model, "mode": mode, "k": k, "true": CLASS_NAMES[t],
                                  "pred": CLASS_NAMES[q], "n": conf[t, q], "row_pct": 100 * conf[t, q] / conf[t].sum()})
    return pd.DataFrame(res_rows), pd.DataFrame(ovr_rows_), pd.DataFrame(conf_rows), pd.DataFrame(stab_rows)


def build_diffs(entries, boot, y, w):
    pairs, rows = [], []
    ks = sorted({k for (_, mode, k) in entries if mode != "ref"})
    for mode in ("own", "same"):
        for k in ks:
            for a, b in [("Forest (own, tuned)", "Scaled partial sum"), ("Forest (own, tuned)", "CART (own, tuned)"),
                         ("CART (own, tuned)", "Scaled partial sum"), ("Logistic regression", "Scaled partial sum")]:
                pairs.append((mode, k, (a, mode, k), (b, mode, k)))
    ref = {name: (name, "ref", kk) for name, kk in REFS.values()}
    for k, rname in [(2, REFS["PHQ-2"][0]), (2, REFS["Faro rule"][0]), (3, REFS["Faro rule"][0]),
                     (3, REFS["Faro-style tree"][0])]:
        pairs.append(("ref", k, ("Scaled partial sum", "own", k), ref[rname]))
        pairs.append(("ref", k, ("CART (own, tuned)", "own", k), ref[rname]))
    for mode, k, A, B_ in pairs:
        if A not in entries or B_ not in entries:
            continue
        for mt in METRICS_CI:
            d = boot[A][mt] - boot[B_][mt]
            pt = metrics_from_conf(conf_matrix(y, entries[A], w))[mt] - metrics_from_conf(conf_matrix(y, entries[B_], w))[mt]
            lo, hi, se = ci(d)
            rows.append({"mode": mode, "k": k, "A": A[0], "B": B_[0], "metric": mt, "diff": float(pt),
                         "lo": lo, "hi": hi, "se": se, "ci_excludes_0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def plot_curves(res, mode, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
    d = res[res["mode"] == mode]
    for a, (mt, title) in zip(ax, [("macro_f1", "Macro-F1"), ("f1_mod", "Moderate-class F1")]):
        for model in MODELS:
            g = d[d.model == model].sort_values("k")
            if g.empty:
                continue
            line, = a.plot(g.k, g[mt], marker="o", ms=4, label=model)
            if model in ("Scaled partial sum", "Forest (own, tuned)"):
                a.fill_between(g.k, g[f"{mt}_lo"], g[f"{mt}_hi"], alpha=0.12, color=line.get_color())
        for short, (name, kk), mk, c in [("PHQ-2", REFS["PHQ-2"], "s", "k"), ("Faro rule", REFS["Faro rule"], "*", "tab:red"),
                                         ("Faro-style tree", REFS["Faro-style tree"], "^", "tab:brown")]:
            r = res[(res.model == name) & (res["mode"] == "ref")]
            if len(r):
                a.errorbar(r.k, r[mt], yerr=[r[mt] - r[f"{mt}_lo"], r[f"{mt}_hi"] - r[mt]], fmt=mk, color=c,
                           ms=8, capsize=3, label=name, zorder=5)
        a.set_title(f"{title} vs items used (nested CV, '{mode}' subsets)")
        a.set_xlabel("k items"); a.set_ylabel(title)
    ax[1].legend(fontsize=6.5)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)


def report(outdir, ckpt_dir, ks, y, w, folds, cfg):
    entries, choices, skipped = assemble(ckpt_dir, ks, y, w, folds)
    if skipped:
        print(f"k values not finished (skipped in outputs): {skipped}")
    if not any(m != "ref" for (_, m, _) in entries):
        print("nothing finished yet - no outputs written")
        return
    print(f"bootstrap: {cfg['boot']} resamples of patterns ...", flush=True)
    boot = bootstrap(entries, y, w, cfg["boot"], seed=cfg["seed"])
    res, ovr, conf, stab = build_tables(entries, choices, boot, y, w)
    diffs = build_diffs(entries, boot, y, w)
    for name, df in [("nested_results", res), ("nested_ovr", ovr), ("nested_confusion", conf), ("nested_choices", choices),
                     ("nested_stability", stab), ("nested_diffs", diffs)]:
        df.round(4).to_csv(os.path.join(outdir, name + ".csv"), index=False)
    plot_curves(res, "own", os.path.join(outdir, "nested_curve_own.png"))
    plot_curves(res, "same", os.path.join(outdir, "nested_curve_same.png"))

    main_ = res[res["mode"] != "ref"]
    for mode in ("own", "same"):
        print(f"\nNested macro-F1 by k  (mode = {mode})")
        print(main_[main_["mode"] == mode].pivot_table(index="model", columns="k", values="macro_f1").round(3).to_string())
    print("\nNested moderate-class F1 by k  (mode = own)")
    print(main_[main_["mode"] == "own"].pivot_table(index="model", columns="k", values="f1_mod").round(3).to_string())
    print("\nReference rows (95% CI)")
    for _, r in res[res["mode"] == "ref"].iterrows():
        print(f"  {r.model:52s} k={r.k}  macro-F1 {r.macro_f1:.3f} [{r.macro_f1_lo:.3f}, {r.macro_f1_hi:.3f}]  "
              f"moderate F1 {r.f1_mod:.3f}")

    # optimism: inner (selection) score minus outer (honest) score
    if len(choices):
        c = choices[choices["mode"] == "own"].groupby(["model", "k"])[["inner_macro_f1", "outer_macro_f1"]].mean()
        c["inner_minus_outer"] = c.inner_macro_f1 - c.outer_macro_f1
        print("\nSelection gap = mean inner-CV score minus mean outer-fold score (own mode; rough indicator)")
        print(c["inner_minus_outer"].unstack("k").round(3).to_string())
    if len(stab):
        s = stab[stab["mode"] == "own"].pivot_table(index="model", columns="k", values="folds_choosing_modal")
        print(f"\nSubset stability: number of the {N_OUTER} outer folds that chose the most common subset (own mode)")
        print(s.round(0).astype(int).to_string())

    # nested vs the non-nested curve from results.py
    if os.path.exists("curve_own.csv"):
        old = pd.read_csv("curve_own.csv")
        names = {"Scaled partial sum": "Scaled partial sum", "Logistic regression": "Logistic regression",
                 "CART (own, tuned)": "CART (own, tuned)", "Forest (own, tuned)": "Forest (own, tuned)"}
        old = old[old.model.isin(names)].pivot_table(index="model", columns="k", values="macro_f1")
        new = main_[main_["mode"] == "own"].pivot_table(index="model", columns="k", values="macro_f1")
        common_k = [k for k in new.columns if k in old.columns]
        common_m = [m for m in new.index if m in old.index]
        if common_k and common_m:
            print("\nNested minus non-nested macro-F1 (curve_own.csv).  Near 0 = earlier numbers were not optimistic")
            print((new.loc[common_m, common_k] - old.loc[common_m, common_k]).round(3).to_string())
    print(f"\nfiles written to {outdir}/")


# =============================== self-test ===============================
def selftest():
    from sklearn.metrics import cohen_kappa_score, f1_score

    def tune_ref(v, yt, wt, vmax):                              # the original loop from results.py
        H = np.zeros((NCLS, vmax + 1))
        for c in range(NCLS):
            np.add.at(H[c], v[yt == c], wt[yt == c])
        best, arg = -1, (0, 0)
        for a in range(-1, vmax + 1):
            for b in range(a, vmax + 1):
                cells = [slice(0, a + 1), slice(a + 1, b + 1), slice(b + 1, vmax + 1)]
                f = 0
                for c in range(NCLS):
                    tp = H[c][cells[c]].sum(); pp = sum(H[j][cells[c]].sum() for j in range(NCLS)); ap = H[c].sum()
                    f += (2 * tp / (pp + ap)) if (pp + ap) > 0 else 0
                if f / NCLS > best:
                    best, arg = f / NCLS, (a, b)
        return arg

    rng = np.random.default_rng(0)
    for k in (1, 2, 3, 5, 9):
        for _ in range(5):
            vmax = 3 * k
            v = rng.integers(0, vmax + 1, 600)
            yt = np.digitize(v + rng.integers(-3, 4, 600), [vmax / 3, 2 * vmax / 3])
            wt = rng.integers(1, 30, 600).astype(float)
            assert tune_cutoffs(v, yt, wt, vmax) == tune_ref(v, yt, wt, vmax), (k,)
    print("tune_cutoffs (vectorised) == results.py loop: OK")

    yt, pr = rng.integers(0, 3, 2000), rng.integers(0, 3, 2000)
    pr = np.where(rng.random(2000) < 0.6, yt, pr)
    wt = rng.integers(1, 9, 2000).astype(float)
    m = metrics_from_conf(conf_matrix(yt, pr, wt))
    f = f1_score(yt, pr, average=None, sample_weight=wt)
    assert np.allclose([m["f1_min"], m["f1_mod"], m["f1_sev"]], f) and np.isclose(m["macro_f1"], f.mean())
    assert np.isclose(m["qwk"], cohen_kappa_score(yt, pr, weights="quadratic", sample_weight=wt))
    assert np.isclose(m["acc"], np.average(yt == pr, weights=wt))
    assert np.isclose(m["critical"], np.average(np.abs(yt - pr) == 2, weights=wt))
    stack = metrics_from_conf(np.stack([conf_matrix(yt, pr, wt)] * 3))
    assert stack["macro_f1"].shape == (3,) and np.allclose(stack["macro_f1"], m["macro_f1"])
    print("macro-F1 / per-class F1 / QWK / accuracy vs sklearn: OK")

    Xa = rng.integers(0, 4, (400, 3)); ya = (Xa.sum(1) > 4).astype(int) + (Xa.sum(1) > 7); wa = np.ones(400)
    assert (make_lookup([0, 1, 2])(Xa, ya, wa, Xa) == ya).all()
    unseen = make_lookup([0, 1, 2])(Xa[:5] * 0, ya[:5] * 0, wa[:5], np.array([[3, 3, 3]]))
    assert unseen[0] == 0
    print("lookup table (memorises, unseen -> majority): OK")

    ev = np.array([0, 1, 2, 1]); pe = np.array([0, 1, 2, 1]); we = np.array([5., 3., 2., 1.])
    assert np.isclose(metrics_from_conf(conf_matrix(ev, pe, we))["macro_f1"], 1.0)
    o = ovr_rows(conf_matrix(ev, pe, we))
    assert all(np.isclose(r["sensitivity"], 1) and np.isclose(r["specificity"], 1) for r in o)
    print("one-vs-rest metrics on a perfect classifier: OK")
    print("ALL SELF-TESTS PASSED")


# =============================== main ===============================
def main():
    ap = argparse.ArgumentParser(description="Nested CV for PHQ-9 item budgets")
    ap.add_argument("--preset", choices=list(PRESETS), default="smoke")
    ap.add_argument("--k", type=int, nargs="*", default=None, help="item budgets to run (default 1..9)")
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--report-only", action="store_true", help="rebuild outputs from saved checkpoints")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    cfg = dict(PRESETS[args.preset], seed=SEED, preset=args.preset)
    outdir = args.outdir or f"nested_{args.preset}"
    ckpt_dir = os.path.join(outdir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    cfg_path = os.path.join(outdir, "config.json")
    cfg_json = json.dumps(cfg, sort_keys=True)
    if os.path.exists(cfg_path):
        if open(cfg_path).read() != cfg_json:
            sys.exit(f"settings in {args.preset} changed since the checkpoints in {ckpt_dir} were made. "
                     f"Delete that folder (or pass --outdir somewhere new) to start fresh.")
    else:
        open(cfg_path, "w").write(cfg_json)

    X, y, w = load_train()
    folds = list(StratifiedKFold(N_OUTER, shuffle=True, random_state=SEED).split(X, y))   # same as results.py
    ks = args.k or list(range(1, 10))
    print(f"train rows {int(w.sum())}, unique patterns {len(y)}, preset={args.preset}, k={ks}, jobs={args.jobs}")

    if not args.report_only:
        tasks = []
        for f, (tr, va) in enumerate(folds):
            if load_ckpt(ckpt_dir, f"ref_f{f}.pkl") is None:
                tasks.append(("ref", f, (f, X, y, w, tr, va, cfg, ckpt_dir)))
        for k in sorted(ks, reverse=True):                                  # biggest jobs first
            for f, (tr, va) in enumerate(folds):
                if load_ckpt(ckpt_dir, f"k{k}_f{f}.pkl") is None:
                    tasks.append((k, f, (k, f, X, y, w, tr, va, cfg, ckpt_dir)))
        done_already = N_OUTER * (len(ks) + 1) - len(tasks)
        print(f"{len(tasks)} tasks to run ({done_already} already finished and reused)", flush=True)
        t0, finished = time.time(), 0

        def work(kind, a):
            return run_ref_task(*a) if kind == "ref" else run_task(*a)

        if args.jobs > 1 and tasks:
            from joblib import Parallel, delayed
            try:
                gen = Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
                    delayed(work)(kind, a) for kind, _, a in tasks)
            except TypeError:                                              # older joblib
                gen = iter(Parallel(n_jobs=args.jobs)(delayed(work)(kind, a) for kind, _, a in tasks))
            for k, f, sec in gen:
                finished += 1
                print(f"  [{finished}/{len(tasks)}] k={k} fold={f} ({sec:.0f}s, {time.time() - t0:.0f}s elapsed)", flush=True)
        else:
            for kind, _, a in tasks:
                k, f, sec = work(kind, a)
                finished += 1
                print(f"  [{finished}/{len(tasks)}] k={k} fold={f} ({sec:.0f}s, {time.time() - t0:.0f}s elapsed)", flush=True)

    report(outdir, ckpt_dir, ks, y, w, folds, cfg)


if __name__ == "__main__":
    main()