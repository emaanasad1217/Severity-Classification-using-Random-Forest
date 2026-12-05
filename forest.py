"""Random forest from scratch (bagging + per-split feature subsampling + OOB), built on CART.py.
Run:  python forest.py   (needs CART.py, PHQ_data.csv, osf_train_idx.npy in the same folder)"""
import time
import numpy as np
from CART import CART          # your verified CART file (class CART)


def weighted_f1(y, p, w, ncls=3):
    f = []
    for c in range(ncls):
        tp = w[(y == c) & (p == c)].sum(); fp = w[(y != c) & (p == c)].sum(); fn = w[(y == c) & (p != c)].sum()
        f.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
    return np.array(f)


class RandomForest:
    def __init__(self, n_trees=100, max_depth=None, min_samples_leaf=1, max_features="sqrt",
                 class_weight=None, random_state=0, min_weight_leaf=0):
        self.min_weight_leaf = min_weight_leaf     # min total weight (respondents) in a leaf
        self.n_trees, self.max_depth, self.min_samples_leaf = n_trees, max_depth, min_samples_leaf
        self.max_features, self.class_weight, self.random_state = max_features, class_weight, random_state

    def _mf(self, k):
        if self.max_features == "sqrt": return max(1, int(round(np.sqrt(k))))
        if self.max_features == "half": return max(1, k // 2)
        if self.max_features in (None, "all"): return k
        return min(int(self.max_features), k)

    def fit(self, X, y, sample_weight=None):
        """X rows should be UNIQUE patterns; sample_weight = how many respondents gave each pattern.
        Bootstrap draws patterns (not respondents), so OOB patterns have no identical twin in-bag."""
        X = np.asarray(X, int); y = np.asarray(y, int); n, k = X.shape
        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
        self.n_classes_ = C = int(y.max()) + 1
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        oob_sum, oob_cnt = np.zeros((n, C)), np.zeros(n)
        self.oob_curve = []                                    # (n_trees, OOB error, OOB macro-F1)
        for b in range(self.n_trees):
            draw = rng.integers(0, n, n)                       # pattern-level bootstrap
            mult = np.bincount(draw, minlength=n)              # how often each pattern was drawn
            inbag = mult > 0
            tree = CART(self.max_depth, self.min_samples_leaf, self._mf(k), self.class_weight,
                        random_state=int(rng.integers(1 << 31)), min_weight_leaf=self.min_weight_leaf)
            tree.fit(X[inbag], y[inbag], sample_weight=(w * mult)[inbag])
            self.trees.append(tree)
            oob = ~inbag
            if oob.any():
                oob_sum[oob] += tree.predict_proba(X[oob]); oob_cnt[oob] += 1
            seen = oob_cnt > 0
            p = oob_sum[seen].argmax(1)
            self.oob_curve.append((b + 1, np.average(p != y[seen], weights=w[seen]),
                                   weighted_f1(y[seen], p, w[seen], C).mean()))
        seen = oob_cnt > 0
        self.oob_proba_ = np.where(seen[:, None], oob_sum / np.maximum(oob_cnt, 1)[:, None], np.nan)
        self.oob_pred_ = np.where(seen, np.nan_to_num(self.oob_proba_).argmax(1), -1)
        self.oob_seen_ = seen
        self.oob_error_ = np.average(self.oob_pred_[seen] != y[seen], weights=w[seen])
        self.oob_f1_ = weighted_f1(y[seen], self.oob_pred_[seen], w[seen], C)     # per class
        return self

    def predict_proba(self, X):
        return np.mean([t.predict_proba(X) for t in self.trees], axis=0)   # average class probabilities

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


# ======================= tests + demo =======================
def load_train_patterns():
    import pandas as pd
    ITEMS = [f"PHQ{i}" for i in range(1, 10)]
    raw = pd.read_csv("PHQ_data.csv").iloc[np.load("osf_train_idx.npy")]       # train rows only
    s = raw[ITEMS].sum(axis=1)
    raw = raw.assign(y=pd.cut(s, [-1, 9, 19, 27], labels=[0, 1, 2]).astype(int))
    pat = raw.groupby(ITEMS + ["y"]).size().reset_index(name="w")
    return pat[ITEMS].to_numpy(), pat["y"].to_numpy(), pat["w"].to_numpy().astype(float)


def test_basic(X, y, w):
    f1 = RandomForest(20, 5, 5, random_state=1).fit(X, y, w)
    f2 = RandomForest(20, 5, 5, random_state=1).fit(X, y, w)
    assert (f1.predict(X) == f2.predict(X)).all(), "not reproducible with the same seed"
    assert np.allclose(f1.predict_proba(X).sum(1), 1)
    print("reproducible + probabilities sum to 1: OK")


def compare_with_sklearn(X, y, w):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold
    import pandas as pd
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    out = []
    for cols in ([0, 1, 2], [0, 2, 4, 6, 8], list(range(9))):
        mine, sk = np.zeros(len(y), int), np.zeros(len(y), int)
        for tr, va in folds:
            m = RandomForest(100, 8, 5, "sqrt", random_state=0).fit(X[tr][:, cols], y[tr], w[tr])
            s = RandomForestClassifier(100, max_depth=8, min_samples_leaf=5, max_features="sqrt",
                                       n_jobs=-1, random_state=0).fit(X[tr][:, cols], y[tr], sample_weight=w[tr])
            mine[va], sk[va] = m.predict(X[va][:, cols]), s.predict(X[va][:, cols])
        full = RandomForest(100, 8, 5, "sqrt", random_state=0).fit(X[:, cols], y, w)
        out.append({"k": len(cols), "cv_macroF1_mine": weighted_f1(y, mine, w).mean(),
                    "cv_macroF1_sklearn": weighted_f1(y, sk, w).mean(),
                    "oob_macroF1_mine": full.oob_f1_.mean(), "oob_err_mine": full.oob_error_})
    df = pd.DataFrame(out); print(df.round(4).to_string(index=False))
    assert (df.cv_macroF1_mine - df.cv_macroF1_sklearn).abs().max() < 0.03, "differs from sklearn"
    assert (df.oob_macroF1_mine - df.cv_macroF1_mine).abs().max() < 0.05, "OOB does not track CV"
    print("forest vs sklearn (CV macro-F1 within 0.03) and OOB tracks CV: OK")


def oob_curve_plot(X, y, w):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for cols in ([0, 1, 2], list(range(9))):
        f = RandomForest(200, 8, 5, "sqrt", random_state=0).fit(X[:, cols], y, w)
        c = np.array(f.oob_curve); ax.plot(c[:, 0], c[:, 1], label=f"k={len(cols)} items")
    ax.set_xlabel("number of trees B"); ax.set_ylabel("OOB error"); ax.legend()
    ax.set_title("OOB error vs B (OSF train, pattern-level bootstrap)")
    plt.tight_layout(); plt.savefig("oob_curve.png", dpi=150); print("saved oob_curve.png")


if __name__ == "__main__":
    t0 = time.time(); X, y, w = load_train_patterns()
    print(f"train rows {int(w.sum())}, unique patterns {len(y)}")
    test_basic(X, y, w); compare_with_sklearn(X, y, w); oob_curve_plot(X, y, w)
    print(f"done in {time.time() - t0:.0f}s")