import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, librosa
def spectral_flux(y, sr, n_fft=2048, hop=512, gate_db=40.0):
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)); e = (S ** 2).sum(0)
    keep = e >= e.max() * 10 ** (-gate_db / 10)
    Sn = S / (np.linalg.norm(S, axis=0, keepdims=True) + 1e-12)          # level-invariant frames
    fl = np.linalg.norm(np.diff(Sn, axis=1), axis=0); k = keep[1:] & keep[:-1]
    fl = fl[k] if k.sum() > 3 else fl
    return float(fl.mean()), float(fl.var())
def band_fraction(y, sr, lo=2000.0, hi=5000.0, n_fft=2048, hop=512):
    P = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)) ** 2; f = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    return float(P[(f >= lo) & (f <= hi)].sum() / (P.sum() + 1e-12))
def f0_jump_rate(y, sr, fmin=50.0, fmax=2000.0, thresh_st=1.0, min_prob=0.0, hop=512, frame=2048):
    # pyin smooths f0 tracks, so a "jump" = pitch step > 1 semitone between consecutive 23 ms frames (both confidently voiced)
    f0, v, p = librosa.pyin(y.astype(np.float32), fmin=fmin, fmax=fmax, sr=sr, frame_length=frame, hop_length=hop)
    ok = v & np.isfinite(f0) & (p >= min_prob)
    if ok.sum() < 10: return np.nan, float(ok.mean())                  # essentially unvoiced -> undefined
    st = 12 * np.log2(np.where(ok, f0, np.nan) / fmin); pair = ok[1:] & ok[:-1]
    jumps = (np.abs(np.diff(st)) > thresh_st) & pair
    return float(jumps.sum() / (pair.sum() * hop / sr + 1e-9)), float(ok.mean())   # jumps per voiced second
def hnr_db(y, sr, fmin=50.0, fmax=1000.0, frame=2048, hop=512, gate_db=40.0):
    lo, hi = int(sr / fmax), int(sr / fmin); vals = []; en = []
    frames = librosa.util.frame(y, frame_length=frame, hop_length=hop).T
    for x in frames:
        x = x - x.mean(); e = float(np.dot(x, x)); en.append(e)
        if e < 1e-10: vals.append(np.nan); continue
        X = np.fft.rfft(x * np.hanning(len(x)), 2 * len(x)); ac = np.fft.irfft(np.abs(X) ** 2)[:hi + 1]
        r = np.max(ac[lo:hi + 1]) / (ac[0] + 1e-12); r = np.clip(r, 1e-3, 1 - 1e-3); vals.append(10 * np.log10(r / (1 - r)))
    vals = np.array(vals); en = np.array(en); k = en >= en.max() * 10 ** (-gate_db / 10)
    return float(np.nanmedian(vals[k])) if np.isfinite(vals[k]).any() else np.nan
def crest_db(y): return float(20 * np.log10(np.max(np.abs(y)) / (np.sqrt(np.mean(y ** 2)) + 1e-12)))
def loudness_range(y, sr, win=0.4, hop=0.1):
    w, h = int(win * sr), int(hop * sr); L = np.array([10 * np.log10(np.mean(y[i:i + w] ** 2) + 1e-12) for i in range(0, len(y) - w + 1, h)])
    L = L[L > L.max() - 50]
    return float(np.percentile(L, 95) - np.percentile(L, 10))
def all_features(y, sr):
    from roughness import roughness_features
    r = roughness_features(y, sr); fm, fv = spectral_flux(y, sr); jr, vf = f0_jump_rate(y, sr); hn = hnr_db(y, sr)
    if not (hn > 0): jr = np.nan                     # f0 metrics only for periodic clips (median HNR > 0 dB)
    return dict(rough_depth=r['rough_depth'], rough_ratio=r['rough_ratio'], flux_mean=fm, flux_var=fv, band_2_5k=band_fraction(y, sr),
                f0_jump_rate=jr, voiced_frac=vf, hnr_db=hn, crest_db=crest_db(y), loudness_range=loudness_range(y, sr))
def compute_clip(row):               # top-level function so joblib workers can import it
    import soundfile as sf
    y, sr = sf.read(row['path']); return dict(id=row['id'], **all_features(y.astype(np.float64), sr))
