# Reduced-Item PHQ-9 Severity Prediction

Predicting the PHQ-9 severity band from only *k* of the 9 items, with a **CART and a random forest written from scratch**, compared against simple baselines and the published 3-item rule of Faro et al. (2025).

> **Scope.** The target is a *questionnaire severity band* (minimal/mild, moderate, severe) derived from the item sum. It is **not a clinical diagnosis**. Item 9 (thoughts of self-harm) must still be asked directly; no short-form severity band replaces it.

## Research question

Does an ensemble improve the weak middle (moderate) class, and what does it cost in item budget and interpretability?

The severity label is a thresholded sum of the same items (`<10`, `10-19`, `>=20`), so with all 9 items a sum rule is perfect. The real question appears when only *k* items are observed and the missing items' contribution is unknown.

## Repository layout

```
├── README.md
├── requirements.txt
├── .gitignore
├── data.py               # load, validate, label, group-aware 80/20 split (test split locked)
├── CART.py               # Gini CART from scratch + self-tests vs sklearn
├── forest.py             # random forest from scratch (bagging, OOB) + tests vs sklearn
├── curve_own.py          # item-budget curve on the TRAIN split (group-CV), incl. Faro baselines
├── nested_cv.py          # nested CV: item choice and tuning inside training folds only
├── final_test.py         # one-shot evaluation on the locked test split
├── osf_train_idx.npy     # split indices (kept so the split is reproducible)
├── osf_test_idx.npy
├── results/
│   ├── figures/          # plots
│   └── tables/           # CSV results
└── docs/                 # project status report
```

## Data

- **Source:** the OSF repository of Faro et al., <https://osf.io/ntsuf/> (PHQ-9 item scores 0-3 and a severity label).
- **Not included in this repo.** Download the PHQ-9 file and save it as `PHQ_data.csv` in the repository root (columns `PHQ1` ... `PHQ9`, `PHQ_9_Qua`).
- **Size used:** 51,486 rows, 18,039 unique response patterns.
- **Split:** group-aware stratified 80/20 split with `StratifiedGroupKFold` (seed 42), grouping identical response patterns so no pattern appears in both train and test.

| Split | Rows | Unique patterns | Minimal/mild | Moderate | Severe |
|---|---|---|---|---|---|
| Train | 41,188 | 14,464 | 13,754 | 16,507 | 10,927 |
| Test (locked) | 10,298 | 3,575 | 3,439 | 4,127 | 2,732 |

**Caveat:** the OSF file likely pools several survey waves, including data used by Faro et al. to derive their rule. It has no wave column, so the baseline comparison is not fully independent. External validation (Doi et al., NHANES) is planned.

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put PHQ_data.csv in the repository root

python data.py            # split + summary table (writes osf_train_idx.npy, osf_test_idx.npy, osf_summary.csv)
python CART.py            # self-tests; must end with "CART vs sklearn: OK"
python forest.py          # self-tests + OOB curve (oob_curve.png)
python -u curve_own.py    # item-budget curve on the train split (about 30 minutes)
python -u nested_cv.py    # nested CV (slow)
python -u final_test.py   # RUN ONCE: opens the locked test split
```

Scripts write their outputs to the working directory; move figures and CSVs into `results/` afterwards.

### Test-set protocol

The decision rule (which model, which item budgets) is written at the top of `final_test.py` and committed **before** the test split is opened (tag `pre-final-test`). Items, cutoffs and hyperparameters are chosen on the training split only and saved to `final_frozen_choices.json`. After the single test run a lock file prevents reuse, and re-running only reloads the saved predictions.

## Models compared (identical item budget *k*)

| Model | Role |
|---|---|
| Majority class | Floor |
| PHQ-2 (items 1, 2, tuned cutoffs) | Standard short form |
| Faro rule (items 2, 4, 8, frozen) | Published 3-item rule, applied unchanged |
| Faro-style tree (own CART, depth 2, items 2, 4, 8) | Their tree shape, our implementation |
| Scaled partial sum (tuned cutoffs) | Simple, interpretable baseline |
| Logistic regression | Linear baseline |
| CART (own, tuned) | Single tree |
| Random forest (own, tuned) | Ensemble |
| Lookup table | Best any model can do with the chosen items (reference) |

Metrics: per-class F1 (focus on the moderate class), macro-F1, accuracy, quadratic weighted kappa, mean class-distance error, critical-error rate (minimal <-> severe), one-vs-rest AUC, confusion matrices, and paired bootstrap confidence intervals (resampling unique patterns).

## Results so far (group-CV on the training split)

*Provisional. These are cross-validation estimates on the training split; item choice and tuning share the folds, so they are slightly optimistic. Locked-test results will be added after the final run.*

- **Faro's rule reproduces on our data** (macro-F1 0.746 vs 0.751 computed from the paper's Figure 5 tree).
- **At k = 3, free models beat the rigid 4-leaf rule.** On Faro's own items (2, 4, 8), partial sum, CART and forest reach about 0.81 macro-F1 (moderate-class F1 0.73-0.76) against 0.746 (0.700) for the frozen rule, so most of the gap is **model shape**. Choosing items 2, 4, 7 instead adds about 0.013 (macro-F1 about 0.82).
- **Forests do not beat a plain sum rule.** The forest matches a single tree up to k = 5, beats it only from k = 6, and never beats the scaled partial sum, which is the right shape for a thresholded-sum label (partial sum reaches 1.000 at k = 9, forest 0.946).
- **Item budget:** k = 2 (items 4, 6) scores 0.775 macro-F1 vs 0.708 for the fixed PHQ-2; the gain per extra item shrinks after k = 3.
- **No serious errors from k = 3 up:** minimal <-> severe confusions are about 0%.

## Limitations

- Self-report data from a non-probability online sample (over 90% women in the original study).
- Possible overlap between the OSF data and the data used to derive the Faro rule.
- Labels are thresholded sums of the same items, so the task measures how well partial information recovers a known rule.
- The best item subsets are not nested across *k* and tend to drop item 9.
- Interpretability analysis (permutation importance, surrogate tree) and external validation are still to be done.

## References

1. Faro A, Tejada J, Al-Delaimy W. Severity classification of anxiety and depression using GAD-7 and PHQ-9: national cross-sectional study applying CART models. *JMIR Public Health Surveill.* 2025;11:e72591. doi:10.2196/72591
2. Colledani D, Anselmi P, Robusto E. Machine learning-decision tree classifiers in psychiatric assessment: an application to the diagnosis of major depressive disorder. *Psychiatry Res.* 2023;322:115127.
3. Breiman L. Random forests. *Mach Learn.* 2001;45:5-32.
4. Doi S, et al. Factorial validity and invariance of the PHQ-9 among clinical and non-clinical populations. *PLOS ONE.* 2018;13(7):e0199235.

## Authors

Emaan Asad, Fatimah Motiwala, Lamia Munir Shaikh.
## External validation (Doi, NHANES 2021-2023)
Download the Doi supplement (pone.0199235.s001.xlsx, PLOS ONE 2018, doi:10.1371/journal.pone.0199235) and NHANES 2021-2023 DPQ_L.xpt (CDC) into this folder, then run:

    python data_doi.py
    python data_nhanes.py
    python external_validation.py --doi doi_clean.csv --nhanes nhanes_clean.csv --out results/external
    python external_models.py --frozen results/test_data/final_frozen_choices.json --out results/external_models

The cleaned CSVs (doi_clean.csv, nhanes_clean.csv) are committed, so the last two commands run without downloading anything. PHQ_data.csv (OSF) is still needed for external_models.py and is not committed.
