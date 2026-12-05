"""CART (Gini) from scratch for integer features 0..3, plus self-tests against hand examples and sklearn.
Run:  python CART.py      (needs PHQ_data.csv and osf_train_idx.npy for the sklearn comparison)"""
import numpy as np

NVAL = 4  # features take values 0,1,2,3 -> candidate splits are x <= 0, 1, 2


def gini(counts):
    """Gini impurity from (weighted) class counts."""
    t = counts.sum()
    return 0.0 if t <= 0 else 1.0 - np.sum((counts / t) ** 2)


class CART:
    def __init__(self, max_depth=None, min_samples_leaf=1, max_features=None,
                 class_weight=None, random_state=None, min_weight_leaf=0):
        self.min_weight_leaf = min_weight_leaf     # min total weight (respondents) in a leaf
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf   # counted in rows (like sklearn), not weights
        self.max_features = max_features           # None = all; int = random subset tried at each split (forest)
        self.class_weight = class_weight           # None or "balanced"
        self.rng = np.random.default_rng(random_state)

    # ---------- fit ----------
    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, int); y = np.asarray(y, int)
        self.n_classes_ = int(y.max()) + 1
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float).copy()
        if self.class_weight == "balanced":
            tot = np.bincount(y, weights=w, minlength=self.n_classes_)
            w = w * (w.sum() / (self.n_classes_ * np.maximum(tot, 1e-12)))[y]
        self.n_features_ = X.shape[1]
        self.feat, self.thr, self.left, self.right, self.value = [], [], [], [], []
        self._build(X, y, w, depth=0)
        self.feat, self.thr = np.array(self.feat), np.array(self.thr)
        self.left, self.right = np.array(self.left), np.array(self.right)
        self.value = np.array(self.value)
        return self

    def _new_node(self, counts):
        self.feat.append(-1); self.thr.append(-1); self.left.append(-1); self.right.append(-1)
        self.value.append(counts)
        return len(self.feat) - 1

    def _best_split(self, X, y, w):
        C, n = self.n_classes_, len(y)
        parent = np.bincount(y, weights=w, minlength=C)
        wt, g_parent = parent.sum(), gini(parent)
        feats = np.arange(self.n_features_)
        if self.max_features is not None and self.max_features < self.n_features_:
            feats = self.rng.choice(feats, self.max_features, replace=False)
        best = (1e-12, None, None)                 # (gain, feature, threshold)
        for f in feats:
            # weighted class counts and row counts per feature value: shape (NVAL, C)
            cw = np.bincount(X[:, f] * C + y, weights=w, minlength=NVAL * C).reshape(NVAL, C)
            cn = np.bincount(X[:, f], minlength=NVAL)
            cw_l, cn_l = np.cumsum(cw, 0), np.cumsum(cn)
            for t in range(NVAL - 1):
                nl = cn_l[t]; nr = n - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf: continue
                L = cw_l[t]; R = parent - L
                wl, wr = L.sum(), R.sum()
                if wl <= 0 or wr <= 0: continue
                if wl < self.min_weight_leaf or wr < self.min_weight_leaf: continue
                gain = g_parent - (wl / wt) * gini(L) - (wr / wt) * gini(R)
                if gain > best[0]: best = (gain, f, t)
        return best

    def _build(self, X, y, w, depth):
        counts = np.bincount(y, weights=w, minlength=self.n_classes_)
        node = self._new_node(counts)
        if (len(np.unique(y)) == 1 or (self.max_depth is not None and depth >= self.max_depth)
                or len(y) < 2 * self.min_samples_leaf):
            return node
        gain, f, t = self._best_split(X, y, w)
        if f is None: return node
        m = X[:, f] <= t
        self.feat[node], self.thr[node] = f, t
        self.left[node] = self._build(X[m], y[m], w[m], depth + 1)
        self.right[node] = self._build(X[~m], y[~m], w[~m], depth + 1)
        return node

    # ---------- predict ----------
    def _leaf_ids(self, X):
        X = np.asarray(X, int); idx = np.zeros(len(X), int)
        while True:
            internal = self.feat[idx] >= 0
            if not internal.any(): return idx
            f, t = self.feat[idx[internal]], self.thr[idx[internal]]
            go_left = X[internal, f] <= t
            idx[internal] = np.where(go_left, self.left[idx[internal]], self.right[idx[internal]])

    def predict_proba(self, X):
        v = self.value[self._leaf_ids(X)]
        return v / v.sum(1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    # ---------- interpretability helpers ----------
    def rules(self, names=None):
        """One rule per leaf: list of (conditions, predicted class)."""
        names = names or [f"x{i}" for i in range(self.n_features_)]
        out = []
        def walk(n, conds):
            if self.feat[n] < 0:
                out.append((" AND ".join(conds) or "TRUE", int(self.value[n].argmax()))); return
            f, t = names[self.feat[n]], self.thr[n]
            walk(self.left[n], conds + [f"{f} <= {t}"]); walk(self.right[n], conds + [f"{f} > {t}"])
        walk(0, []); return out

    def n_leaves(self): return int((self.feat < 0).sum())
    def items_used(self): return sorted(set(self.feat[self.feat >= 0].tolist()))


# ======================= self-tests =======================
def test_gini_by_hand():
    assert abs(gini(np.array([5., 5.])) - 0.5) < 1e-12
    assert abs(gini(np.array([10., 0.]))) < 1e-12
    assert abs(gini(np.array([2., 1., 1.])) - 0.625) < 1e-12      # 1 - (.25+.0625+.0625)... = 0.625
    print("gini hand-computed: OK")

def test_toy_tree():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 2], [2, 3], [3, 2], [3, 3]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    t = CART(max_depth=3).fit(X, y)
    assert (t.predict(X) == y).all() and t.n_leaves() == 2
    print("toy tree: OK; rules:", t.rules(["a", "b"]))

def test_weights_equal_duplicates():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 4, (60, 4)); y = (X.sum(1) > 6).astype(int) + (X.sum(1) > 9)
    w = rng.integers(1, 4, 60)
    t1 = CART(max_depth=4).fit(X, y, sample_weight=w)
    t2 = CART(max_depth=4).fit(np.repeat(X, w, 0), np.repeat(y, w))
    Xt = rng.integers(0, 4, (500, 4))
    assert (t1.predict(Xt) == t2.predict(Xt)).mean() > 0.99
    print("weights == duplicated rows: OK")

def test_min_weight_leaf():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 4, (300, 4)); y = (X.sum(1) > 6).astype(int) + (X.sum(1) > 9)
    w = rng.integers(1, 6, 300)
    a = CART(max_depth=5, min_weight_leaf=25).fit(X, y, sample_weight=w)
    from sklearn.tree import DecisionTreeClassifier
    b = DecisionTreeClassifier(max_depth=5, min_samples_leaf=25, random_state=0).fit(np.repeat(X, w, 0), np.repeat(y, w))
    Xt = rng.integers(0, 4, (2000, 4))
    assert (a.predict(Xt) == b.predict(Xt)).mean() > 0.97
    print("min_weight_leaf on weighted rows == min_samples_leaf on duplicated rows: OK")

def compare_with_sklearn():
    import pandas as pd
    from sklearn.tree import DecisionTreeClassifier
    ITEMS = [f"PHQ{i}" for i in range(1, 10)]
    raw = pd.read_csv("PHQ_data.csv").iloc[np.load("osf_train_idx.npy")]   # train rows only
    s = raw[ITEMS].sum(axis=1); y = pd.cut(s, [-1, 9, 19, 27], labels=[0, 1, 2]).astype(int).to_numpy()
    X = raw[ITEMS].to_numpy()
    rows = []
    for cols in ([0, 1], [0, 1, 2, 3], list(range(9))):
        for depth in (3, 5, None):
            for leaf in (1, 25):
                a = CART(max_depth=depth, min_samples_leaf=leaf).fit(X[:, cols], y)
                b = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(X[:, cols], y)
                pa, pb = a.predict(X[:, cols]), b.predict(X[:, cols])
                rows.append((len(cols), depth, leaf, (pa == pb).mean(), (pa == y).mean(), (pb == y).mean(),
                             a.n_leaves(), b.get_n_leaves()))
    df = pd.DataFrame(rows, columns=["k", "depth", "leaf", "agree", "acc_mine", "acc_sk", "leaves_mine", "leaves_sk"])
    print(df.round(4).to_string(index=False))
    assert df.agree.min() > 0.99 and (df.acc_mine - df.acc_sk).abs().max() < 0.005
    print("CART vs sklearn: OK (agreement > 99%, accuracy within 0.5 pt)")


if __name__ == "__main__":
    test_gini_by_hand(); test_toy_tree(); test_weights_equal_duplicates(); test_min_weight_leaf(); compare_with_sklearn()