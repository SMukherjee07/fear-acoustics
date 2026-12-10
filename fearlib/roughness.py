import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, welch
EDGES = [400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500]
ROUGH = (30.0, 150.0)   # Hz, roughness range
TOTAL = (0.5, 150.0)    # Hz, reference range for the ratio
def band_stats(y, sr, floor_db=40.0):
    rows = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        if hi >= sr / 2: break
        b = sosfiltfilt(butter(4, [lo, hi], btype='band', fs=sr, output='sos'), y)
        env = np.abs(hilbert(b)); m = env.mean()
        if m < 1e-8: rows.append([lo, hi, 0.0, np.nan, np.nan]); continue
        f, P = welch(env / m - 1.0, fs=sr, nperseg=int(sr), noverlap=int(sr) // 2, window='hann', detrend=False)
        df = f[1] - f[0]
        pr = P[(f >= ROUGH[0]) & (f <= ROUGH[1])].sum() * df
        pt = P[(f >= TOTAL[0]) & (f <= TOTAL[1])].sum() * df
        rows.append([lo, hi, float(np.mean(b ** 2)), float(pr / (pt + 1e-12)), float(np.sqrt(2 * pr))])
    s = np.array(rows, dtype=float)
    emax = np.nanmax(s[:, 2]) if len(s) else 0.0
    used = (s[:, 2] >= emax * 10 ** (-floor_db / 10)) & np.isfinite(s[:, 3]) & (emax > 0)
    return np.column_stack([s, used.astype(float)])          # lo, hi, energy, ratio, depth, used
def roughness_features(y, sr, return_bands=False):
    s = band_stats(y, sr); u = s[:, 5] == 1
    if not u.any():
        out = dict(rough_ratio=np.nan, rough_depth=np.nan, rough_ratio_unw=np.nan, rough_depth_max=np.nan, n_bands_used=0)
    else:
        w = s[u, 2] / s[u, 2].sum()
        out = dict(rough_ratio=float((w * s[u, 3]).sum()), rough_depth=float((w * s[u, 4]).sum()),
                   rough_ratio_unw=float(s[u, 3].mean()), rough_depth_max=float(s[u, 4].max()), n_bands_used=int(u.sum()))
    if return_bands: out['bands'] = s
    return out
