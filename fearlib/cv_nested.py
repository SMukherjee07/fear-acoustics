"""fearlib/cv_nested.py - corrected CV (Amendment 8). cv.py stays unchanged so original results reproduce."""
import hashlib, json, os
from importlib.metadata import version
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from fearlib import cv as CV

EST_SEEDS = tuple(range(20))   # point estimate + CI
TEST_SEEDS = tuple(range(5))   # test statistic, observed AND permuted (prefix of EST_SEEDS)
CS_INTERP, CS_EMB = (0.01, 0.1, 1.0, 10.0), (0.0001, 0.001, 0.01, 0.1, 1.0)
CS_TITLE = (0.01, 0.1, 1.0, 10.0, 100.0)


def spec(model='lr', prep='numeric', Cs=CS_INTERP, indicator_idx=()):
    return dict(model=model, prep=prep, Cs=list(Cs), indicator_idx=list(indicator_idx))


def _prep(s):
    if s['prep'] == 'tfidf':
        from sklearn.feature_extraction.text import TfidfVectorizer
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents='unicode')
    return CV.Prep(tuple(s['indicator_idx']))


def _lr(C):
    return LogisticRegression(C=C, class_weight='balanced', max_iter=5000)


def _fold(X, y, g, tr, te, seed, s):
    if s['model'] == 'ebm':  # no tuning, so no inner loop
        p = _prep(s)
        return CV.ebm_fp(p.fit_transform(X[tr]), y[tr], g[tr], p.transform(X[te]), seed)
    score = np.zeros(len(s['Cs']))
    for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(np.zeros(len(tr)), y[tr], g[tr]):
        p = _prep(s)  # fitted on the inner training rows ONLY
        Za, Zb = p.fit_transform(X[tr[a]]), p.transform(X[tr[b]])
        score += [balanced_accuracy_score(y[tr[b]], _lr(C).fit(Za, y[tr[a]]).predict(Zb)) for C in s['Cs']]
    best_C, best = s['Cs'][0], -1.0
    for C, v in zip(s['Cs'], score / 3):
        if v > best + 1e-12:  # ties -> stronger regularisation
            best_C, best = C, v
    p = _prep(s)
    return _lr(best_C).fit(p.fit_transform(X[tr]), y[tr]).predict_proba(p.transform(X[te]))[:, 1]


def oof(X, y, g, s, seeds):
    P = np.full((len(y), len(seeds)), np.nan)
    for j, seed in enumerate(seeds):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g):
            P[te, j] = _fold(X, y, g, tr, te, seed, s)
    assert not np.isnan(P).any()
    return P


def block_permute(y, g, rng):
    """Exchange whole uploader label vectors among uploaders with the same clip count."""
    blocks = {}
    for u in np.unique(g):
        i = np.flatnonzero(g == u)
        blocks.setdefault(len(i), []).append(i)
    out = y.copy()
    for same in blocks.values():
        for dst, j in zip(same, rng.permutation(len(same))):
            out[dst] = y[same[j]]
    return out


def _null_one(X, yp, g, s):
    return CV.ba_seeds(oof(X, yp, g, s, TEST_SEEDS), yp).mean()


def fingerprint(X, y, g, ids, s):
    h = hashlib.sha256()
    for a in (X, y, g, ids):
        a = np.asarray(a)
        h.update(str((a.shape, a.dtype.kind)).encode())
        h.update(json.dumps(a.tolist()).encode() if a.dtype.kind in 'OUS' else np.ascontiguousarray(a).tobytes())
    cfg = dict(spec=s, est=EST_SEEDS, test=TEST_SEEDS,
               code=[hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in (__file__, CV.__file__)],
               libs=[version(p) for p in ('numpy', 'scikit-learn') + (('interpret',) if s['model'] == 'ebm' else ())])
    h.update(json.dumps(cfg, sort_keys=True).encode())
    return h.hexdigest()[:16]


def boot_diff(Pa, Pb, y, g, B=2000, seed=0):
    """Uploader-cluster CI of BA(Pa) - BA(Pb) on the same resamples."""
    ug, inv = np.unique(g, return_inverse=True)
    inv, rng = inv.ravel(), np.random.default_rng(seed)
    corr = lambda Q: np.where(y[:, None] == 1, Q >= 0.5, Q < 0.5).astype(float)
    D = corr(Pa) - corr(Pb)
    pos, neg = (y == 1).astype(float), (y == 0).astype(float)
    out = np.full(B, np.nan)
    for b in range(B):
        w = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[inv].astype(float)
        a, c = w * pos, w * neg
        if a.sum() and c.sum():
            out[b] = ((a @ D / a.sum() + c @ D / c.sum()) / 2).mean()
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def evaluate(name, X, y, g, ids, s, cache_dir, n_perm, B=2000, n_jobs=-1, rng_seed=12345):
    os.makedirs(cache_dir, exist_ok=True)
    stem = f'{cache_dir}/{name}_{fingerprint(X, y, g, ids, s)}'  # any change -> new file, never stale
    if os.path.exists(stem + '_P.npy'):
        P = np.load(stem + '_P.npy')
    else:
        P = oof(X, y, g, s, EST_SEEDS)
        CV._save(P, stem + '_P.npy')
    T = CV.ba_seeds(P[:, :len(TEST_SEEDS)], y).mean()
    null = list(np.load(stem + '_null.npy')) if os.path.exists(stem + '_null.npy') else []
    rng = np.random.default_rng(rng_seed)
    perms = [block_permute(y, g, rng) for _ in range(n_perm)]
    with Parallel(n_jobs=n_jobs) as par:
        while len(null) < n_perm:
            null += par(delayed(_null_one)(X, yp, g, s) for yp in perms[len(null):len(null) + 10])
            CV._save(np.array(null), stem + '_null.npy')
            print(f'{name}: {len(null)}/{n_perm}', end='\r')
    null = np.array(null[:n_perm])
    lo, hi = CV.boot_ba(P, y, g, B)
    p = (1 + (null >= T - 1e-12).sum()) / (1 + len(null))
    r = dict(name=name, ba=CV.ba_seeds(P, y).mean(), ci_lo=lo, ci_hi=hi, auc=CV.auc_seeds(P, y).mean(),
             test_stat=T, null_mean=null.mean(), null_p95=np.percentile(null, 95), p_perm=p,
             above_chance=bool(lo > 0.5 and p < 0.05))
    print(f"{name}: BA {r['ba']:.3f} [{lo:.3f}, {hi:.3f}] p={p:.3f}")
    return r, P
