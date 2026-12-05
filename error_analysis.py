"""ERROR ANALYSIS: why is the middle class hard, and where does the information run out?

DESCRIPTIVE ONLY. It reads the frozen models' saved test predictions (final_test_preds.npz) and the frozen choices
(final_frozen_choices.json). Nothing is refitted, tuned or selected here, so it cannot leak back into the models.

Parts
  A  error rate vs the true 9-item total (distance to the 9/10 and 19/20 cutoffs)
  B  direction of the moderate-class errors, and how many cutoffs each class has to be kept away from
  C  headroom: how much better could ANY classifier do with exactly the chosen items (lookup-table oracle)
  D  unseen items: how much the dropped items vary, and how errors grow with them
  E  item 9 (thoughts of self-harm): what a severity band misses

Needs in the same folder: PHQ_data.csv, osf_train_idx.npy, osf_test_idx.npy,
                          final_test_preds.npz, final_frozen_choices.json
Writes: error_by_total.csv, error_by_zone.csv, boundary_exposure.csv, moderate_direction.csv, headroom.csv,
        unseen_items.csv, error_by_residual.csv, item9_check.csv, error_analysis.png"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PATH, NC = "PHQ_data.csv", 3
ITEMS = [f"PHQ{i}" for i in range(1, 10)]
CUTS = (9.5, 19.5)                      # between totals 9|10 and 19|20
S, F, FR, LK = "Scaled partial sum", "Forest (own, tuned)", "Faro rule (items 2,4,8, frozen)", "Lookup (CV)"
KEY_K = (2, 3, 6)

# ======================= data =======================
raw = pd.read_csv(PATH)
def collapse(df):
    df = df.assign(y=pd.cut(df[ITEMS].sum(axis=1), [-1, 9, 19, 27], labels=[0, 1, 2]).astype(int))
    p = df.groupby(ITEMS + ["y"]).size().reset_index(name="w")
    return p[ITEMS].to_numpy(), p["y"].to_numpy(), p["w"].to_numpy().astype(float)
Xtr, ytr, wtr = collapse(raw.iloc[np.load("osf_train_idx.npy")])
Xte, yte, wte = collapse(raw.iloc[np.load("osf_test_idx.npy")])
Z = np.load("final_test_preds.npz")
assert (Z["yte"] == yte).all() and np.allclose(Z["wte"], wte), "saved predictions do not match this test split"
choices = json.load(open("final_frozen_choices.json"))
pred = lambda name, k: Z[f"p::{name}|{k}"].astype(int)
tot = Xte.sum(1); band = lambda t: np.where(t <= 9, 0, np.where(t <= 19, 1, 2))
dist = np.minimum(np.abs(tot - CUTS[0]), np.abs(tot - CUTS[1]))
zone = np.where(dist <= 1.5, "near (totals 8-11, 18-21)", np.where(dist <= 3.5, "mid (6-7, 12-13, 16-17, 22-23)", "far"))
views = {"respondents": wte, "patterns": np.ones(len(yte))}
sub = lambda k: choices[str(k)]["sum"]["items"]
print(f"test set: {int(wte.sum())} respondents, {len(yte)} unique patterns", flush=True)

# ======================= A: error vs distance to the cutoffs =======================
models = [(S, k) for k in KEY_K] + [(F, 3), (FR, 3)]
mname = lambda m: f"{m[0].split(' (')[0]} k={m[1]}"
rowsT, rowsZ = [], []
for t in range(28):
    r = {"total": t, "respondents": wte[tot == t].sum(), "patterns": int((tot == t).sum())}
    for m in models:
        e = pred(*m) != yte; ww = wte[tot == t]
        r[mname(m)] = np.nan if ww.sum() == 0 else (ww * e[tot == t]).sum() / ww.sum()
    rowsT.append(r)
tabT = pd.DataFrame(rowsT); tabT.to_csv("error_by_total.csv", index=False)
for vname, base in views.items():
    for m in models:
        e = (pred(*m) != yte).astype(float); allerr = (base * e).sum()
        for zn in ["near (totals 8-11, 18-21)", "mid (6-7, 12-13, 16-17, 22-23)", "far"]:
            msk = zone == zn
            rowsZ.append({"view": vname, "model": mname(m), "zone": zn, "share_of_respondents": base[msk].sum() / base.sum(),
                          "error_rate": (base[msk] * e[msk]).sum() / max(base[msk].sum(), 1e-12),
                          "share_of_all_errors": (base[msk] * e[msk]).sum() / allerr})
tabZ = pd.DataFrame(rowsZ); tabZ.to_csv("error_by_zone.csv", index=False)

# ======================= B: direction of moderate errors; boundary exposure =======================
def cm_of(yt, yp, wt): return np.bincount(yt * NC + yp, weights=wt, minlength=NC * NC).reshape(NC, NC)
rowsD = []
for m in models:
    cm = cm_of(yte, pred(*m), wte); mod = cm[1]; err = mod[0] + mod[2]
    lo = tot <= 14; hi = tot >= 15; p = pred(*m)
    rowsD.append({"model": mname(m), "moderate_recall": mod[1] / mod.sum(), "moderate_to_minimal": mod[0] / mod.sum(),
                  "moderate_to_severe": mod[2] / mod.sum(), "share_of_moderate_errors_to_minimal": mod[0] / max(err, 1e-12),
                  "minimal_to_moderate": cm[0, 1] / cm[0].sum(), "severe_to_moderate": cm[2, 1] / cm[2].sum(),
                  "mod_lowhalf_called_minimal": (wte[(yte == 1) & lo & (p == 0)]).sum() / wte[(yte == 1) & lo].sum(),
                  "mod_highhalf_called_severe": (wte[(yte == 1) & hi & (p == 2)]).sum() / wte[(yte == 1) & hi].sum()})
tabD = pd.DataFrame(rowsD); tabD.to_csv("moderate_direction.csv", index=False)
Xall = np.vstack([Xtr, Xte]); yall = np.concatenate([ytr, yte]); wall = np.concatenate([wtr, wte]); tall = Xall.sum(1)
near_all = np.isin(tall, [8, 9, 10, 11, 18, 19, 20, 21])
expo = pd.DataFrame([{"class": cn, "cutoffs_to_stay_away_from": c, "share_of_respondents_within_2_points": wall[(yall == i) & near_all].sum() / wall[yall == i].sum()}
                     for i, (cn, c) in enumerate([("minimal/mild", 1), ("moderate", 2), ("severe", 1)])]); expo.to_csv("boundary_exposure.csv", index=False)

# ======================= C: headroom (lookup-table oracle on exactly the chosen items) =======================
def f1s(cm):
    tp = np.diag(cm); return 2 * tp / np.maximum(2 * tp + cm.sum(0) - tp + cm.sum(1) - tp, 1e-12)
rowsH = []
for k in range(1, 10):
    cols = sub(k); a, b = choices[str(k)]["sum"]["cutoffs"]
    P = Xall[:, cols].sum(1); rule = np.where(P <= a, 0, np.where(P <= b, 1, 2))
    key = np.zeros(len(P), np.int64)
    for c in cols: key = key * 4 + Xall[:, c]
    u, inv = np.unique(key, return_inverse=True)
    tab = np.bincount(inv * NC + yall, weights=wall, minlength=len(u) * NC).reshape(-1, NC)
    oracle = tab.argmax(1)[inv]; cellN = tab.sum(1)
    dense = wall[cellN[inv] >= 30].sum() / wall.sum()
    mf = lambda p: f1s(cm_of(yall, p, wall)).mean()
    rowsH.append({"k": k, "items": "-".join(str(c + 1) for c in cols), "cells": len(u), "share_in_cells_with_30plus": dense,
                  "sum_rule_macroF1_all_data": mf(rule), "oracle_lookup_macroF1_all_data": mf(oracle),
                  "headroom": mf(oracle) - mf(rule), "oracle_reliable": "yes" if dense >= 0.95 else "no (cells too sparse)",
                  "sum_rule_macroF1_test": f1s(cm_of(yte, pred(S, k), wte)).mean(), "forest_macroF1_test": f1s(cm_of(yte, pred(F, k), wte)).mean(),
                  "lookup_CV_macroF1_test": f1s(cm_of(yte, pred(LK, k), wte)).mean()})
tabH = pd.DataFrame(rowsH); tabH.to_csv("headroom.csv", index=False)

# ======================= D: unseen items =======================
rowsU, rowsR = [], []
for k in range(1, 10):
    cols = sub(k); other = [c for c in range(9) if c not in cols]
    Ptr = Xtr[:, cols].sum(1); Dtr = Xtr[:, other].sum(1) if other else np.zeros(len(Xtr))
    Pte = Xte[:, cols].sum(1); Dte = Xte[:, other].sum(1) if other else np.zeros(len(Xte))
    vmax = 3 * k; ED = np.zeros(vmax + 1); SD = np.zeros(vmax + 1)
    for v in range(vmax + 1):
        mk = Ptr == v
        if wtr[mk].sum() > 0:
            ED[v] = np.average(Dtr[mk], weights=wtr[mk]); SD[v] = np.sqrt(np.average((Dtr[mk] - ED[v]) ** 2, weights=wtr[mk]))
    err = (pred(S, k) != yte)
    rowsU.append({"k": k, "items_dropped": 9 - k, "mean_dropped_sum": np.average(Dte, weights=wte),
                  "mean_sd_of_dropped_sum_given_kept": np.average(SD[Pte], weights=wte),
                  "sum_rule_error_rate_test": (wte * err).sum() / wte.sum()})
    if k in KEY_K:
        R = np.abs(Dte - ED[Pte])
        for lab, lo_, hi_ in [("0-1", 0, 1), ("1-2", 1, 2), ("2-3", 2, 3), ("3+", 3, 99)]:
            mk = (R >= lo_) & (R < hi_)
            rowsR.append({"k": k, "abs_surprise_in_dropped_items": lab, "share_of_respondents": wte[mk].sum() / wte.sum(),
                          "error_rate": (wte[mk] * err[mk]).sum() / max(wte[mk].sum(), 1e-12)})
tabU = pd.DataFrame(rowsU); tabU.to_csv("unseen_items.csv", index=False)
tabR = pd.DataFrame(rowsR); tabR.to_csv("error_by_residual.csv", index=False)

# ======================= E: item 9 =======================
i9 = Xte[:, 8]; rowsI = []
for thr in (1, 2):
    mk = i9 >= thr
    for m in models:
        p = pred(*m)
        rowsI.append({"item9_at_least": thr, "model": mname(m), "respondents_with_item9": wte[mk].sum(), "share_of_test": wte[mk].sum() / wte.sum(),
                      "share_called_minimal_mild": wte[mk & (p == 0)].sum() / wte[mk].sum(), "share_truly_minimal_mild": wte[mk & (yte == 1 * 0)].sum() / wte[mk].sum()})
tabI = pd.DataFrame(rowsI); tabI.to_csv("item9_check.csv", index=False)
i9band = pd.DataFrame([{"true_band": cn, "share_with_item9_ge1": wall[(yall == i) & (Xall[:, 8] >= 1)].sum() / wall[yall == i].sum(),
                        "share_with_item9_ge2": wall[(yall == i) & (Xall[:, 8] >= 2)].sum() / wall[yall == i].sum()} for i, cn in enumerate(["minimal/mild", "moderate", "severe"])])
first9 = {k: (8 in sub(k)) for k in range(1, 10)}

# ======================= printed summary =======================
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 40)
print("\n===== A. Errors by distance to the cutoffs (zone shares; respondent view) =====")
print(tabZ[tabZ.view == "respondents"].pivot_table(index="model", columns="zone", values=["error_rate", "share_of_all_errors"]).round(3).to_string())
print("\nrespondents per zone:", tabZ[(tabZ.view == "respondents") & (tabZ.model == mname(models[0]))][["zone", "share_of_respondents"]].round(3).to_dict("records"))
print("\n----- unique-pattern view -----")
print(tabZ[tabZ.view == "patterns"].pivot_table(index="model", columns="zone", values=["error_rate", "share_of_all_errors"]).round(3).to_string())
print("\n===== B. Direction of errors =====")
print(tabD.round(3).to_string(index=False))
print("\nBoundary exposure (all 51,486 respondents):"); print(expo.round(3).to_string(index=False))
print("\n===== C. Headroom: lookup-table oracle on the frozen items vs the sum rule (all respondents) =====")
print(tabH[["k", "items", "cells", "share_in_cells_with_30plus", "sum_rule_macroF1_all_data", "oracle_lookup_macroF1_all_data", "headroom", "oracle_reliable"]].round(3).to_string(index=False))
print("\n===== D. Unseen items =====")
print(tabU.round(3).to_string(index=False)); print("\nError rate by how surprising the dropped items were (|dropped sum - typical for that kept sum|):")
print(tabR.round(3).to_string(index=False))
print("\n===== E. Item 9 (thoughts of self-harm) =====")
print(i9band.round(3).to_string(index=False)); print("\nShare of respondents who endorse item 9 that the rule calls MINIMAL/MILD (test set):")
print(tabI[["item9_at_least", "model", "respondents_with_item9", "share_called_minimal_mild"]].round(3).to_string(index=False))
print("\nFrozen subsets that contain item 9:", [k for k, v in first9.items() if v], "(none below k=7)" if not any(first9[k] for k in range(1, 7)) else "")
print("NOTE: a severity band is NOT a substitute for asking item 9 directly.")

# ======================= figure =======================
fig, ax = plt.subplots(2, 3, figsize=(17, 9))
a = ax[0, 0]
for m in [(S, 2), (S, 3), (S, 6), (FR, 3)]: a.plot(tabT.total, tabT[mname(m)], marker="o", ms=3, label=mname(m))
for c in CUTS: a.axvline(c, color="k", ls="--", lw=0.8)
a.set_title("A. Error rate vs true 9-item total\n(dashed = cutoffs 9|10 and 19|20)", fontsize=10); a.set_xlabel("true total"); a.set_ylabel("error rate"); a.legend(fontsize=7)
a = ax[0, 1]; zr = tabZ[tabZ.view == "respondents"]; zs = ["near (totals 8-11, 18-21)", "mid (6-7, 12-13, 16-17, 22-23)", "far"]
w_ = 0.18
for i, m in enumerate(models):
    d = zr[zr.model == mname(m)].set_index("zone").loc[zs]; a.bar(np.arange(3) + i * w_, d.error_rate, w_, label=mname(m))
a.set_xticks(np.arange(3) + 0.36); a.set_xticklabels(["near cutoff", "mid", "far"]); a.set_title("A. Error rate by distance zone", fontsize=10); a.legend(fontsize=7); a.set_ylabel("error rate")
a = ax[0, 2]; a.bar(expo["class"], expo.share_of_respondents_within_2_points, color=["tab:blue", "tab:orange", "tab:green"])
for i, r in expo.iterrows(): a.text(i, r.share_of_respondents_within_2_points + 0.01, f"{r.cutoffs_to_stay_away_from} cutoff(s)", ha="center", fontsize=8)
a.set_title("B. Share of each class within 2 points of a cutoff", fontsize=10); a.set_ylabel("share of class")
a = ax[1, 0]; a.plot(tabH.k, tabH.sum_rule_macroF1_all_data, "o-", label="sum rule (all data)")
rel = tabH.oracle_reliable == "yes"; a.plot(tabH.k[rel], tabH.oracle_lookup_macroF1_all_data[rel], "s-", label="oracle lookup (reliable)")
a.plot(tabH.k[~rel], tabH.oracle_lookup_macroF1_all_data[~rel], "s:", color="gray", label="oracle lookup (cells too sparse)")
a.plot(tabH.k, tabH.forest_macroF1_test, "^-", label="forest (test)"); a.set_title("C. Headroom with the chosen items", fontsize=10); a.set_xlabel("k items"); a.set_ylabel("macro-F1"); a.legend(fontsize=7)
a = ax[1, 1]; a.bar(tabU.k, tabU.mean_sd_of_dropped_sum_given_kept, color="tab:gray", label="SD of dropped-items sum")
a2 = a.twinx(); a2.plot(tabU.k, tabU.sum_rule_error_rate_test, "ro-", label="sum-rule error rate (test)"); a.set_xlabel("k items kept")
a.set_ylabel("SD of dropped sum given kept sum"); a2.set_ylabel("error rate"); a.set_title("D. Unseen items grow as k shrinks, and so do errors", fontsize=10)
a = ax[1, 2]
for k in KEY_K:
    d = tabR[tabR.k == k]; a.plot(d.abs_surprise_in_dropped_items, d.error_rate, "o-", label=f"k={k}")
a.set_title("D. Error rate vs how surprising the dropped items were", fontsize=10); a.set_xlabel("|dropped sum - typical for that kept sum|"); a.set_ylabel("error rate"); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig("error_analysis.png", dpi=150); plt.close()
print("\nsaved: error_by_total.csv error_by_zone.csv boundary_exposure.csv moderate_direction.csv headroom.csv "
      "unseen_items.csv error_by_residual.csv item9_check.csv error_analysis.png")