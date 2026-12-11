
"""fearlib/cv.py - grouped-CV classification utilities (frozen at Amendment 5; 04_blackbox must import, not rewrite).

Folds depend only on (y, groups, seed), so any feature matrix with the same row order, labels and
groups gets IDENTICAL folds -> paired comparison of interpretable features vs embeddings.
All scoring uses balanced accuracy (BA) at probability 0.5 (models output balanced-prior probabilities).
"""
import os
import warnings
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

CS = (0.01, 0.1, 1.0, 10.0)


class Prep(BaseEstimator, TransformerMixin):
    """Fit on training rows only: median-impute NaN, add missing-indicators for indicator_idx, z-score."""

    def __init__(self, indicator_idx=()):
        self.indicator_idx = indicator_idx

    def _imp(self, X):
        X = np.array(X, float)
        miss = np.isnan(X)
        X = np.where(miss, self.med_, X)
        idx = list(self.indicator_idx)
        ind = miss[:, idx].astype(float) if idx else np.empty((len(X), 0))
        return np.hstack([X, ind])

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            med = np.nanmedian(X, axis=0)
        self.med_ = np.where(np.isnan(med), 0.0, med)
        Z = self._imp(X)
        self.mu_ = Z.mean(0)
        sd = Z.std(0)
        self.sd_ = np.where(sd == 0, 1.0, sd)
        return self

    def transform(self, X):
        return (self._imp(X) - self.mu_) / self.sd_


def _inner(y, g, seed, k=3):
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g))


def fit_lr(Xtr, ytr, gtr, seed):
    """L2 logistic regression, C from inner grouped 3-fold CV (BA); ties -> stronger regularisation."""
    sp = _inner(ytr, gtr, seed)
    best_C, best = CS[0], -1.0
    for C in CS:
        s = np.mean([balanced_accuracy_score(
            ytr[b], LogisticRegression(C=C, class_weight='balanced', max_iter=5000).fit(Xtr[a], ytr[a]).predict(Xtr[b]))
            for a, b in sp])
        if s > best + 1e-12:
            best, best_C = s, C
    m = LogisticRegression(C=best_C, class_weight='balanced', max_iter=5000).fit(Xtr, ytr)
    m.C_chosen_ = best_C
    return m


def lr_fp(Xtr, ytr, gtr, Xte, seed):
    return fit_lr(Xtr, ytr, gtr, seed).predict_proba(Xte)[:, 1]


def fit_ebm(Xtr, ytr, seed, names=None):
    from interpret.glassbox import ExplainableBoostingClassifier
    return ExplainableBoostingClassifier(feature_names=names, interactions=0, random_state=seed).fit(Xtr, ytr)  # main-effects EBM (GAM); pairwise search is ~80x slower


def ebm_fp(Xtr, ytr, gtr, Xte, seed):
    p = fit_ebm(Xtr, ytr, seed).predict_proba(Xte)[:, 1]
    pi = ytr.mean()  # re-weight posterior to balanced priors so 0.5 is the right threshold
    a, b = p * (1 - pi), (1 - p) * pi
    return a / (a + b + 1e-12)


def run_cv(X, y, g, fp, seeds, indicator_idx=(), k=5):
    """Repeated StratifiedGroupKFold. Returns out-of-fold probabilities, shape (n, len(seeds))."""
    P = np.full((len(y), len(seeds)), np.nan)
    for j, s in enumerate(seeds):
        for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=s).split(X, y, g):
            pr = Prep(indicator_idx).fit(X[tr])
            P[te, j] = fp(pr.transform(X[tr]), y[tr], g[tr], pr.transform(X[te]), s)
    assert not np.isnan(P).any()
    return P


def ba_seeds(P, y):
    return np.array([balanced_accuracy_score(y, P[:, j] >= 0.5) for j in range(P.shape[1])])


def auc_seeds(P, y):
    return np.array([roc_auc_score(y, P[:, j]) for j in range(P.shape[1])])


def boot_ba(P, y, g, B=2000, seed=0):
    """Uploader-cluster bootstrap CI of seed-averaged BA (resample uploaders, recompute per-seed BA, average)."""
    ug, inv = np.unique(g, return_inverse=True)
    rng = np.random.default_rng(seed)
    corr = np.where(y[:, None] == 1, (P >= 0.5), (P < 0.5)).astype(float)
    pos, neg = (y == 1).astype(float), (y == 0).astype(float)
    out = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[inv].astype(float)
        r1 = (w * pos) @ corr / (w * pos).sum()
        r0 = (w * neg) @ corr / (w * neg).sum()
        out[b] = ((r1 + r0) / 2).mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def _save(arr, path):
    tmp = str(path) + '.tmp'
    with open(tmp, 'wb') as f:
        np.save(f, arr)
    os.replace(tmp, str(path))


def perm_null(X, y, g, fp, n_perm, cache, indicator_idx=(), seed=12345):
    """Label-permutation null through the identical CV pipeline (1 CV seed per permutation; resumable)."""
    done = list(np.load(str(cache))) if cache and os.path.exists(str(cache)) else []
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(y) for _ in range(n_perm)]
    for i in range(len(done), n_perm):
        P = run_cv(X, perms[i], g, fp, [1000 + i], indicator_idx)
        done.append(ba_seeds(P, perms[i])[0])
        if cache and ((i + 1) % 10 == 0 or i + 1 == n_perm):
            _save(np.array(done), cache)
    return np.array(done)


def evaluate(X, y, g, fp, seeds, indicator_idx=(), n_perm=0, cache=None, B=2000):
    """Observed BA (+ uploader-cluster CI, AUC) and optional permutation null. Caches P and null to disk."""
    pc = f'{cache}_P.npy' if cache else None
    if pc and os.path.exists(pc):
        P = np.load(pc)
    else:
        P = run_cv(X, y, g, fp, seeds, indicator_idx)
        if pc:
            _save(P, pc)
    ba = ba_seeds(P, y)
    lo, hi = boot_ba(P, y, g, B)
    out = dict(ba=ba.mean(), ba_seed_sd=ba.std(), ci_lo=lo, ci_hi=hi, auc=auc_seeds(P, y).mean())
    if n_perm:
        null = perm_null(X, y, g, fp, n_perm, f'{cache}_null.npy' if cache else None, indicator_idx)
        out.update(null_mean=null.mean(), null_p95=np.percentile(null, 95),
                   p_perm=(1 + (null >= out['ba']).sum()) / (1 + len(null)))
    return out, P
