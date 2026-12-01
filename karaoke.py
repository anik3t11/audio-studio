"""Karaoke for the Sing page: take the singer's voice out of a normal song, and find its lyrics.

Voice removal: Demucs (htdemucs, MIT, by Meta/A. Défossez), run offline as a separate process on the Mac's GPU (MPS),
falling back to the CPU. It splits a song into "vocals" and "no_vocals"; the singer sings over no_vocals, and the
vocals can be played softly as a guide. Results are cached per song file in work/karaoke/.

Lyrics: LRCLIB (lrclib.net), a free open lyrics database with time-stamped ("synced") lyrics. Only the song's
title/artist and length are sent. This is the one part of Audio Studio that needs the internet; without it you can
paste lyrics yourself.
"""
import json, os, re, shutil, subprocess, sys, threading, urllib.parse, urllib.request
from pathlib import Path

import engine

OUT = engine.WORK / "karaoke"
JOBS: dict[str, dict] = {}          # song key → {"state": running|done|error, "progress": 0–1, "error": str}
_lock = threading.Lock()
UA = "AudioStudio/1.0 (personal karaoke app)"


def song_key(path: str) -> str:
    st = os.stat(path)
    return engine.key(path, st.st_mtime, st.st_size)


def stems(path: str) -> dict | None:
    """{"music": no_vocals.wav, "voice": vocals.wav} if this song was already split."""
    d = OUT / song_key(path)
    m, v = d / "no_vocals.wav", d / "vocals.wav"
    return {"music": str(m), "voice": str(v)} if m.exists() and v.exists() else None


def _run(path: str, k: str) -> None:
    d = OUT / k
    tmp = OUT / f"{k}.tmp"
    src = engine.WORK / f"kin_{k}.wav"                      # Demucs reads WAV reliably; any input (mp3, m4a, video) → WAV
    try:
        subprocess.run([engine.FF, "-y", "-v", "error", "-i", path, "-vn", "-ac", "2", "-ar", "44100", str(src)], check=True)
        last_err = ""
        for device in ("mps", "cpu"):
            p = subprocess.Popen([sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs", "-d", device,
                                  "-o", str(tmp), "--filename", "{stem}.{ext}", str(src)],
                                 stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True, bufsize=1)
            buf = ""
            while True:
                ch = p.stderr.read(1)
                if not ch: break
                buf = (buf + ch)[-400:]
                if ch in "\r\n":                                 # tqdm: " 45%|████   | 5.85/11.7 [...]"
                    m = re.search(r"([\d.]+)/([\d.]+) \[", buf)
                    if m and float(m.group(2)) > 0:
                        JOBS[k]["progress"] = min(0.99, float(m.group(1)) / float(m.group(2)))
            p.wait()
            if p.returncode == 0: break
            last_err = buf[-300:]
        else:
            raise RuntimeError(last_err or "Demucs failed")
        made = list(tmp.rglob("no_vocals.wav")), list(tmp.rglob("vocals.wav"))
        if not made[0] or not made[1]: raise RuntimeError("Demucs finished without output")
        d.mkdir(parents=True, exist_ok=True)
        made[0][0].replace(d / "no_vocals.wav"); made[1][0].replace(d / "vocals.wav")
        JOBS[k] = {"state": "done", "progress": 1.0}
    except Exception as e:                                       # noqa: BLE001 – shown to the user
        JOBS[k] = {"state": "error", "progress": 0.0, "error": str(e)[-300:]}
    finally:
        src.unlink(missing_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)


def start(path: str) -> dict:
    """Start taking the voice out (if not done or running). Returns the job state."""
    k = song_key(path)
    if stems(path): return {"state": "done", "progress": 1.0, **stems(path)}
    with _lock:
        if JOBS.get(k, {}).get("state") != "running":
            OUT.mkdir(parents=True, exist_ok=True)
            JOBS[k] = {"state": "running", "progress": 0.0}
            threading.Thread(target=_run, args=(path, k), daemon=True).start()
    return JOBS[k]


def status(path: str) -> dict:
    if not Path(path).is_file(): return {"state": "error", "progress": 0.0, "error": "The song file isn't there any more."}
    k = song_key(path)
    if stems(path): return {"state": "done", "progress": 1.0, **stems(path)}
    return JOBS.get(k, {"state": "none", "progress": 0.0})


def tags(path: str) -> dict:
    """Title and artist from the file's tags, else guessed from the file name ("Artist - Title")."""
    err = subprocess.run([engine.FF, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    t = {}
    for line in err.splitlines():
        m = re.match(r"\s+(title|artist)\s*:\s*(.+)$", line, re.I)
        if m and m.group(1).lower() not in t: t[m.group(1).lower()] = m.group(2).strip()
    stem = Path(path).stem
    stem = re.sub(r"[\[(].*?[\])]", " ", stem)                   # drop "(Official Video)", "[Lyrics]" …
    stem = re.sub(r"\b(official|video|audio|lyrics?|lyrical|full song|hd|4k|mp3|karaoke|instrumental)\b", " ", stem, flags=re.I)
    stem = re.sub(r"[_]+|\s+", " ", stem).strip(" -")
    if "title" not in t:
        if " - " in stem: a, b = stem.split(" - ", 1); t.setdefault("artist", a.strip()); t["title"] = b.strip()
        else: t["title"] = stem
    return t


def parse_lrc(text: str) -> list[dict]:
    """'[01:02.50] words' → [{"t": 62.5, "text": "words"}], in time order (a line can carry several stamps)."""
    out = []
    for line in text.splitlines():
        stamps = re.findall(r"\[(\d+):(\d+(?:\.\d+)?)\]", line)
        words = re.sub(r"\[[^\]]*\]", "", line).strip()
        for m, s in stamps: out.append({"t": int(m) * 60 + float(s), "text": words})
    return sorted(out, key=lambda x: x["t"])


def lyrics(query: str, duration: float) -> dict:
    """Best lyrics match from LRCLIB: synced first, closest in length to our song."""
    url = "https://lrclib.net/api/search?" + urllib.parse.urlencode({"q": query})
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=12) as r: found = json.load(r)
    except Exception as e:                                       # noqa: BLE001
        return {"found": False, "error": f"Couldn't reach the lyrics site ({type(e).__name__}). Check the internet, or paste the lyrics."}
    if not found: return {"found": False, "error": "No lyrics found for that. Try other words (song name + singer), or paste them."}
    def score(x):
        dur = x.get("duration") or 0
        off = abs(dur - duration) if dur and duration else 30
        return (0 if x.get("syncedLyrics") else 1, off > 6, off)
    best = sorted(found, key=score)[0]
    synced = bool(best.get("syncedLyrics"))
    lines = parse_lrc(best["syncedLyrics"]) if synced else [{"t": None, "text": l.strip()} for l in (best.get("plainLyrics") or "").splitlines()]
    off = abs((best.get("duration") or 0) - duration) if duration else 0
    return {"found": True, "synced": synced, "lines": lines, "title": best.get("trackName"), "artist": best.get("artistName"),
            "length_matches": off <= 6, "source": "lrclib.net"}
