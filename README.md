# Audio Studio

An offline voice-cleanup and music tool for macOS. Nothing is uploaded anywhere.

- **Editing mode**: AI noise removal (DeepFilterNet) and an ffmpeg voice chain driven by six simple sliders (noise, clarity, warmth, echo, space, punch). It has pro voice styles (radio, podcast, ACX-ready audiobook, YouTube, trailer, storyteller), music/ambience with ducking, loudness targets, a before/after preview of the whole recording (up to 10 minutes; click the waveform to jump), In/Out points to keep only part of a recording (with automatic silence trimming after a mic recording), and export. Video exports keep the picture, cut at the same In/Out points.
- **Sing tab** (/sing, just for fun, karaoke): pick any song; the singer's voice is taken out offline (Demucs htdemucs, on the Mac GPU) and time-stamped lyrics are found on lrclib.net (the only online part; or paste your own). Lyrics scroll karaoke-style while you sing and on playback, and you can hear the original singer softly as a guide. Sing along (it plays in your headphones, lines up automatically and stops when the song ends), then auto-tune Off / Natural / Strong / Robot, music and voice volume, voice echo, and save "… - my cover". Auto-tune (WORLD vocoder via pyworld) pulls each sung note onto the song's key, from Natural (keeps vibrato, glides gently) to Robot (the hard auto-tune effect). The key is detected from the song's music or your voice, or you pick it. Choose a karaoke/instrumental track: it plays in your headphones while you record, is lined up automatically, and is mixed under your voice on export. A "Singing" preset uses light noise removal so long notes aren't eaten.
- **Meeting mode**: takes your live mic, cleans it, and sends it into [BlackHole 2ch](https://existential.audio/blackhole/). Choose "BlackHole 2ch" as the microphone in Zoom, Meet, Teams or FaceTime.
- **Menu-bar app** (`menubar.py`): turns the clean mic on and off, picks the voice style and microphone, and can start at login.
- **Built-in library**: the music and ambience are synthesised in code (`make_library.py`), so they are free to use, including on monetised channels. Put your own files in `library/My sounds/`.

## Setup

```bash
brew install ffmpeg blackhole-2ch
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python menubar.py      # menu-bar app + studio at http://127.0.0.1:8765
# or just the studio:
.venv/bin/python app.py
```

Exports are saved to `~/Desktop/Audio Studio Exports`.
