"""Auto-tune for singing: pull each sung note onto the nearest note of the song's key.

How it works (all offline, on this Mac):
1. WORLD (pyworld) splits the voice into pitch (f0), the voice's tone colour and its breath/noise part.
   That analysis is the slow step (about 13 s per minute of audio), so it is cached per file.
2. Every 5 ms the sung pitch is compared with the notes allowed in the key. The note decision uses the
   pitch smoothed over 150 ms, so vibrato and quick slides don't make it jump between notes.
3. The correction is applied with a "retune speed": Natural lets it glide in slowly and keeps your vibrato;
   Robot snaps instantly and flattens the vibrato (the well-known hard auto-tune effect).
4. WORLD puts the voice back together with the new pitch. The tone colour isn't moved, so it still sounds
   like you (no chipmunk effect).

The key can be detected from the backing track (most reliable) or from the voice itself.
"""
import hashlib, os, subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import lfilter

import engine

FRAME_MS = 5.0
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}
KEYS = [f"{n} {s}" for n in NAMES for s in ("major", "minor")]
# Krumhansl–Kessler key profiles (how much each note "belongs" in a major / minor key)
PROFILE = {"major": np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]),
           "minor": np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])}
VERSION = 2


def _key(*parts): return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


def _pw():
    import warnings
    warnings.filterwarnings("ignore")   # pyworld imports the deprecated pkg_resources
    import pyworld
    return pyworld


def analyse(wav: Path) -> dict:
    """Pitch, tone colour and breath of a mono WAV (cached next to it in work/)."""
    st = os.stat(wav)
    out = engine.WORK / f"world_{_key(wav, st.st_mtime, st.st_size, VERSION)}.npz"
    if out.exists():
        z = np.load(out)
        return {k: z[k] for k in z.files}
    pw = _pw()
    x, fs = sf.read(str(wav), dtype="float64")
    if x.ndim > 1: x = x.mean(1)
    f0, t = pw.harvest(x, fs, f0_floor=65, f0_ceil=1100, frame_period=FRAME_MS)
    sp = pw.cheaptrick(x, f0, t, fs)
    ap = pw.d4c(x, f0, t, fs)
    np.savez(out, f0=f0, sp=sp.astype(np.float32), ap=ap.astype(np.float32), fs=np.array(fs), n=np.array(len(x)))
    return {"f0": f0, "sp": sp, "ap": ap, "fs": np.array(fs), "n": np.array(len(x))}


def _best_key(weights: np.ndarray) -> tuple[str, float]:
    """The key whose profile best matches 12 note weights, and how clearly it won (0–1)."""
    scores = []
    for s, prof in PROFILE.items():
        for root in range(12):
            scores.append((np.corrcoef(weights, np.roll(prof, root))[0, 1], f"{NAMES[root]} {s}"))
    scores.sort(reverse=True)
    return scores[0][1], float(max(0.0, scores[0][0] - scores[1][0]))


def key_from_voice(f0: np.ndarray) -> tuple[str, float]:
    v = f0 > 0
    if v.sum() < 100: return "chromatic", 0.0
    pc = np.mod(np.round(69 + 12 * np.log2(f0[v] / 440)), 12).astype(int)
    return _best_key(np.bincount(pc, minlength=12).astype(float))


def key_from_music(path: str, seconds: int = 150) -> tuple[str, float]:
    """Key of a backing track from its chroma (which notes sound most), cached."""
    st = os.stat(path)
    cache = engine.WORK / f"key_{_key(path, st.st_mtime, st.st_size)}.txt"
    if cache.exists():
        k, c = cache.read_text().split("|"); return k, float(c)
    sr = 22050
    raw = subprocess.run([engine.FF, "-v", "error", "-t", str(seconds), "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32)
    n, hop = 8192, 4096
    if len(x) < n: return "chromatic", 0.0
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop] * np.hanning(n)
    mag = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    band = (freqs >= 60) & (freqs <= 2000)
    pc = np.mod(np.round(69 + 12 * np.log2(freqs[band] / 440)), 12).astype(int)
    energy = np.log1p(mag[:, band]).sum(0)
    k, c = _best_key(np.bincount(pc, weights=energy, minlength=12))
    cache.write_text(f"{k}|{c}")
    return k, c


def label(key: str) -> str:
    """'C major' → 'C major / A minor' (a major key and its relative minor use the same notes, so either is right)."""
    if key not in KEYS: return "every note"
    root, scale = key.split(); r = NAMES.index(root)
    other = f"{NAMES[(r + 9) % 12]} minor" if scale == "major" else f"{NAMES[(r + 3) % 12]} major"
    return f"{key} / {other}"


def allowed_notes(key: str) -> list[int]:
    if key not in KEYS: return list(range(12))           # "chromatic": every semitone is allowed
    root, scale = key.split()
    r = NAMES.index(root)
    return sorted((r + i) % 12 for i in SCALES[scale])


def _snap(m: np.ndarray, allowed: list[int]) -> np.ndarray:
    """Nearest allowed note (in semitones, MIDI numbering) for each pitch."""
    cand = np.round(m)[None, :] + np.array([-2, -1, 0, 1, 2])[:, None]
    ok = np.isin(np.mod(cand, 12), allowed)
    d = np.where(ok, np.abs(cand - m[None, :]), 99.0)
    return cand[np.argmin(d, 0), np.arange(len(m))]


def correct_pitch(f0: np.ndarray, key: str, amount: float) -> np.ndarray:
    """New pitch track. amount 0–100: 0 = very natural (slow, keeps vibrato), 100 = robot (instant, flat notes)."""
    a = min(1.0, max(0.0, amount / 100))
    v = f0 > 0
    if not v.any(): return f0.copy()
    m = np.zeros_like(f0); m[v] = 69 + 12 * np.log2(f0[v] / 440)
    centre = m.copy()
    # smooth each voiced stretch separately, so a gap between phrases doesn't blur two notes together
    edges = np.flatnonzero(np.diff(np.r_[0, v.astype(int), 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        centre[s:e] = median_filter(m[s:e], size=min(31, (e - s) | 1), mode="nearest")
    # the note is always chosen from the smoothed pitch, so vibrato can't flip it between two notes
    target = np.zeros_like(m); target[v] = _snap(centre[v], allowed_notes(key))
    keep_vibrato = a < 0.8
    corr = np.zeros_like(m)
    corr[v] = target[v] - (centre[v] if keep_vibrato else m[v])     # robot: lock exactly onto the note (vibrato flattened)
    speed_ms = 150 * (1 - a) ** 2                           # 150 ms (natural) … 0 ms (robot)
    if speed_ms > 1:
        k = np.exp(-FRAME_MS / speed_ms)
        for s, e in zip(edges[::2], edges[1::2]):           # each phrase starts already corrected, then follows smoothly
            seg = corr[s:e]
            corr[s:e] = lfilter([1 - k], [1, -k], seg, zi=[k * seg[0]])[0]
    out = np.zeros_like(f0)
    out[v] = 440 * 2 ** ((m[v] + corr[v] - 69) / 12)
    return out


def apply(wav: Path, key: str, amount: float) -> tuple[Path, str]:
    """Tuned copy of a mono WAV (cached). key: a name from KEYS, "chromatic", or "auto" (detected from the voice)."""
    a = analyse(wav)
    if key == "auto": key = key_from_voice(a["f0"])[0]
    st = os.stat(wav)
    out = engine.WORK / f"tuned_{_key(wav, st.st_mtime, st.st_size, key, round(amount), VERSION)}.wav"
    if not out.exists():
        pw = _pw()
        f2 = correct_pitch(a["f0"], key, amount)
        fs = int(a["fs"])
        y = pw.synthesize(f2, a["sp"].astype(np.float64), a["ap"].astype(np.float64), fs, frame_period=FRAME_MS)
        y = y[: int(a["n"])]
        peak = np.abs(y).max()
        if peak > 0.99: y = y / peak * 0.99
        sf.write(str(out), y.astype(np.float32), fs)
    return out, key
