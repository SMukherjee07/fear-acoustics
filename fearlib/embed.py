
"""fearlib/embed.py - frozen audio-embedding extractors (frozen at Amendment 6).
04_blackbox, 05_timeline and 08_birds must import these, not re-implement them.
Frozen encoders, no fine-tuning: CLAP (laion/clap-htsat-unfused, 512-d, 48 kHz) and PANNs Cnn14 (AudioSet, 2048-d, 32 kHz).
"""
import numpy as np
import librosa

CLAP_ID = 'laion/clap-htsat-unfused'
_cache = {}


def _device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _rs(a, sr, target):
    a = np.asarray(a, np.float32)
    return a if sr == target else librosa.resample(a, orig_sr=sr, target_sr=target)


def load_clap():
    if 'clap' not in _cache:
        from transformers import ClapModel, ClapProcessor
        m = ClapModel.from_pretrained(CLAP_ID).to(_device()).eval()
        _cache['clap'] = (m, ClapProcessor.from_pretrained(CLAP_ID))
    return _cache['clap']


def embed_clap(arrs, sr, bs=16):
    """arrs: list of 1-D float arrays at sample rate sr -> (n, 512) audio embeddings."""
    import torch
    m, proc = load_clap()
    dev, out = _device(), []
    for i in range(0, len(arrs), bs):
        batch = [_rs(a, sr, 48000) for a in arrs[i:i + bs]]
        try:
            inp = proc(audios=batch, sampling_rate=48000, return_tensors='pt')
        except (TypeError, ValueError):  # newer transformers renamed the kwarg
            inp = proc(audio=batch, sampling_rate=48000, return_tensors='pt')
        inp = {k: v.to(dev) for k, v in inp.items()}
        with torch.no_grad():
            e = m.get_audio_features(**inp)
        if not torch.is_tensor(e):
            e = getattr(e, 'pooler_output', None) if getattr(e, 'pooler_output', None) is not None else e[0]
        out.append(e.float().cpu().numpy())
    return np.vstack(out)


def load_panns():
    if 'panns' not in _cache:
        from panns_inference import AudioTagging
        _cache['panns'] = AudioTagging(checkpoint_path=None, device=_device())
    return _cache['panns']


def embed_panns(arrs, sr, bs=16, seconds=5):
    """arrs: list of 1-D float arrays at sr; each is cut/zero-padded to `seconds` -> (n, 2048) embeddings."""
    at = load_panns()
    n, out = 32000 * seconds, []
    for i in range(0, len(arrs), bs):
        b = []
        for a in arrs[i:i + bs]:
            a = _rs(a, sr, 32000)[:n]
            b.append(np.pad(a, (0, n - len(a))))
        _, emb = at.inference(np.stack(b))
        out.append(np.asarray(emb))
    return np.vstack(out)
