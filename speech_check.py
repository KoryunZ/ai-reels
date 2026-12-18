#!/usr/bin/env python3
"""Listen to the generated clips before assembling: is every scripted line there, in the right language,
in the right voice range, inside its own shot, and at what second?

Usage:
  python3 speech_check.py episodes/ep01.json --clips clips/ --engine flow_omni

Prints one row per line and writes out/<episode>_<engine>/speech.json.
`assemble.py --speech out/<episode>_<engine>/speech.json` then times the captions to the real speech
and evens out the dialogue volume between clips. Exit code 1 means at least one clip should be generated again.

Needs (once):
  pip install sherpa-onnx numpy soundfile
  and the model folders unpacked under models/ (or point --models at them), from
  https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
    sherpa-onnx-nemo-ctc-giga-am-v2-russian-2025-04-19.tar.bz2   Russian, gives the time of every word (167 MB)
    sherpa-onnx-whisper-turbo.tar.bz2                            any language, names the language it hears (564 MB)
  One of the two is enough; with both, each checks the other. Everything runs on this computer.
"""
import argparse
import difflib
import json
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P  # noqa: E402

LANG_CODES = {"russian": "ru", "english": "en", "armenian": "hy", "spanish": "es", "german": "de", "french": "fr",
              "italian": "it", "portuguese": "pt", "turkish": "tr", "arabic": "ar", "ukrainian": "uk", "hindi": "hi",
              "kazakh": "kk", "georgian": "ka", "chinese": "zh", "japanese": "ja", "korean": "ko"}
EXTS = (".mp4", ".mov", ".webm", ".mkv", ".m4v")
SR = 16000
LEAD, TAIL, MIN_SHOW, SENTENCE_GAP = 0.12, 0.30, 0.80, 0.60   # caption timing around the speech, seconds
PITCH_SPLIT = 165.0                                           # Hz: below is a male-range voice, above a female-range one


def need(mod, hint):
    try:
        return __import__(mod)
    except ImportError:
        sys.exit(f"Missing Python package '{mod}'. Install once with: pip install {hint}")


def find_clip(folder, stem):
    return next((folder / (stem + e) for e in EXTS if (folder / (stem + e)).exists()), None)


def find_models(root):
    giga = whisper = None
    for d in sorted(Path(root).glob("*")):
        if not d.is_dir():
            continue
        if "giga" in d.name.lower() and (d / "tokens.txt").exists() and list(d.glob("model*.onnx")):
            giga = d
        enc, dec, tok = sorted(d.glob("*encoder*.onnx")), sorted(d.glob("*decoder*.onnx")), sorted(d.glob("*tokens.txt"))
        if "whisper" in d.name.lower() and enc and dec and tok:
            pick = lambda xs: next((x for x in xs if ".int8." in x.name), xs[0])  # noqa: E731
            whisper = (pick(enc), pick(dec), tok[0])
    return giga, whisper


# ---------- audio ----------

def read_audio(clip, work):
    sf, np = need("soundfile", "soundfile"), need("numpy", "numpy")
    wav = work / (clip.stem + ".wav")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(clip), "-vn", "-ac", "1", "-ar", str(SR),
                        "-c:a", "pcm_s16le", str(wav)], capture_output=True, text=True)
    if r.returncode != 0 or not wav.exists():
        return None
    x, _ = sf.read(str(wav), dtype="float32", always_2d=True)
    return np.ascontiguousarray(x[:, 0])


def clip_duration(clip):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(clip)],
                       capture_output=True, text=True)
    return float(r.stdout.strip())


def scene_cuts(clip, threshold=0.25):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), "-vf",
                        f"select='gt(scene,{threshold})',metadata=print:file=-", "-an", "-f", "null", "-"],
                       capture_output=True, text=True)
    return [round(float(m), 2) for m in re.findall(r"pts_time:([0-9.]+)", r.stdout + r.stderr)]


def level_db(x):
    np = need("numpy", "numpy")
    return float(10 * np.log10(np.mean(x.astype("float64") ** 2) + 1e-12)) if len(x) else -120.0


def pitch_hz(x, fmin=70, fmax=400):
    """Median fundamental frequency of the voiced parts, by autocorrelation. None when nothing is voiced."""
    np = need("numpy", "numpy")
    n, h, out = int(0.04 * SR), int(0.01 * SR), []
    lo, hi = int(SR / fmax), int(SR / fmin)
    for i in range(0, len(x) - n, h):
        w = x[i:i + n] * np.hanning(n)
        if np.sqrt(np.mean(w ** 2)) < 0.006:
            continue
        ac = np.correlate(w, w, "full")[n - 1:]
        ac = ac / (ac[0] + 1e-12)
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] > 0.45:
            out.append(SR / k)
    return float(np.median(out)) if len(out) >= 5 else None


def speech_regions(x):
    """Loud stretches of the clip (start, end). Used for timing only when the recognizer gives no word times."""
    np = need("numpy", "numpy")
    n, h = int(0.04 * SR), int(0.02 * SR)
    count = 1 + max(0, (len(x) - n) // h)
    db = np.array([10 * np.log10(np.mean(x[i * h:i * h + n] ** 2) + 1e-12) for i in range(count)])
    floor, top = np.percentile(db, 15), np.percentile(db, 97)
    on = db > floor + max(8.0, 0.45 * (top - floor))
    regions, start = [], None
    for i, flag in enumerate(list(on) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            regions.append([start * 0.02, i * 0.02 + 0.02])
            start = None
    merged = []
    for a, b in regions:
        if merged and a - merged[-1][1] < 0.25:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= 0.12]


# ---------- recognizers ----------

class Ears:
    def __init__(self, giga, whisper, lang_code, threads=2):
        so = need("sherpa_onnx", "sherpa-onnx")
        self.giga = self.whisper = None
        if giga and lang_code == "ru":
            model = next((m for m in sorted(giga.glob("model*.onnx")) if ".int8." in m.name), sorted(giga.glob("model*.onnx"))[0])
            self.giga = so.OfflineRecognizer.from_nemo_ctc(model=str(model), tokens=str(giga / "tokens.txt"), num_threads=threads)
        if whisper:
            enc, dec, tok = whisper
            self.whisper = so.OfflineRecognizer.from_whisper(encoder=str(enc), decoder=str(dec), tokens=str(tok),
                                                             language="", task="transcribe", num_threads=threads)

    @staticmethod
    def _run(rec, x):
        s = rec.create_stream()
        s.accept_waveform(SR, x)
        rec.decode_stream(s)
        return s.result

    def listen(self, x):
        """Returns (words with times, timing kind, plain texts by recognizer, language heard or None)."""
        texts, lang, words, kind = {}, None, [], "none"
        if self.whisper:
            r = self._run(self.whisper, x)
            texts["whisper"] = r.text.strip()
            lang = (getattr(r, "lang", "") or "").strip("<|>") or None
        if self.giga:
            r = self._run(self.giga, x)
            texts["gigaam"] = r.text.strip()
            cur, t0, t1 = "", 0.0, 0.0
            for tok, ts in list(zip(r.tokens, r.timestamps)) + [(" ", 0.0)]:
                if tok.strip():
                    t0 = ts if not cur else t0
                    cur, t1 = cur + tok.strip(), ts
                elif cur:
                    words.append([cur, round(t0, 2), round(t1 + 0.12, 2)])
                    cur = ""
            kind = "word times"
        elif self.whisper and texts["whisper"]:
            # this recognizer gives no word times: listen to each loud stretch on its own
            # and spread its words over that stretch by word length
            np = need("numpy", "numpy")
            for a, b in speech_regions(x):
                i0, i1 = int(max(a - 0.25, 0) * SR), int((b + 0.25) * SR)
                if i1 - i0 < SR:                      # under a second it mishears: take one second around the stretch
                    i0 = max(0, min(int(((a + b) / 2 - 0.5) * SR), len(x) - SR))
                    i1 = i0 + SR
                said = split_words(self._run(self.whisper, np.ascontiguousarray(x[i0:i1])).text)
                chars, pos = sum(len(w) for w in said), a
                for w in said:
                    step = (b - a) * len(w) / chars
                    words.append([w, round(pos, 2), round(pos + step, 2)])
                    pos += step
            kind = "approximate (by loud stretch)"
        return words, kind, texts, lang


# ---------- matching the script to what was heard ----------

def split_words(text):
    return re.findall(r"[^\W_]+", text.lower().replace("ё", "е"))


def sentences(line):
    return [s.strip() for s in re.findall(r"[^.!?…]+[.!?…]*", line) if s.strip()]


def match_lines(lines, heard):
    """lines: [(shot, text)], heard: [[word, start, end]]. Per script word: index of the heard word or None, and whether it fits."""
    script, owner = [], []
    for i, (_, text) in enumerate(lines):
        for w in split_words(text):
            script.append(w)
            owner.append(i)
    hw = [w[0].lower().replace("ё", "е") for w in heard]
    idx, ok = [None] * len(script), [False] * len(script)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=script, b=hw, autojunk=False).get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                idx[i1 + k], ok[i1 + k] = j1 + k, True
        elif tag == "replace":
            for k in range(min(i2 - i1, j2 - j1)):
                idx[i1 + k] = j1 + k
                ok[i1 + k] = difflib.SequenceMatcher(a=script[i1 + k], b=hw[j1 + k]).ratio() >= 0.75
    used = {j for j in idx if j is not None}
    extra = [heard[j][0] for j in range(len(heard)) if j not in used]
    return script, owner, idx, ok, extra


def captions_for(line, word_ids, idx, heard, clip_end):
    """Caption pieces for one line: one per sentence, joined when the speaker does not pause between them."""
    pieces, pos = [], 0
    for sent in sentences(line):
        n = len(split_words(sent))
        got = [heard[idx[w]] for w in word_ids[pos:pos + n] if idx[w] is not None]
        pos += n
        if got:
            a, b = min(g[1] for g in got), max(g[2] for g in got)
            if pieces and pieces[-1]["start"] is None:
                pieces[-1] = {"text": pieces[-1]["text"] + " " + sent, "start": a, "end": b}
            elif pieces and a - pieces[-1]["end"] <= SENTENCE_GAP:
                pieces[-1]["text"] += " " + sent
                pieces[-1]["end"] = b
            else:
                pieces.append({"text": sent, "start": a, "end": b})
        elif pieces:
            pieces[-1]["text"] += " " + sent
        else:
            pieces.append({"text": sent, "start": None, "end": None})
    pieces = [p for p in pieces if p["start"] is not None]
    for p in pieces:
        a, b = max(0.0, p["start"] - LEAD), min(clip_end, p["end"] + TAIL)
        if b - a < MIN_SHOW:
            b = min(clip_end, a + MIN_SHOW)
            a = max(0.0, b - MIN_SHOW)
        p["start"], p["end"] = round(a, 2), round(b, 2)
    return pieces


def expected_voice(character):
    text = f"{character.get('voice', '')} {character.get('look', '')}".lower()
    if re.search(r"\b(female|woman|girl)\b", text):
        return "high"
    if re.search(r"\b(male|man|boy|baritone|bass)\b", text):
        return "low"
    return None


def check_clip(n, clip, shots, series, ears, lang_code, work):
    dur = clip_duration(clip)
    out = {"file": clip.name, "duration": round(dur, 2), "lines": [], "notes": [], "verdict": "ok"}
    lines = [(s["id"], s["line"]) for s in shots if s.get("line")]
    out["cuts"] = cuts = scene_cuts(clip)
    planned, t = [], 0.0
    for s in shots[:-1]:
        t += s["seconds"]
        planned.append(round(t, 2))
    out["cuts_planned"] = planned
    bounds = [0.0] + cuts + [dur] if len(cuts) == len(planned) else None
    if bounds is None and len(shots) > 1:
        out["notes"].append(f"{len(cuts)} cuts found, {len(planned)} planned: look at the shot order")

    x = read_audio(clip, work)
    if x is None:
        out["notes"].append("no sound in this clip")
        if lines:
            out["verdict"] = "redo"
        return out
    words, kind, texts, lang = ears.listen(x)
    out.update({"heard": texts, "language_heard": lang, "timing": kind, "peak_db": round(level_db(abs(x).max(keepdims=True)), 1)})
    if not lines:
        if words:
            out["notes"].append("speech heard in a clip with no scripted line: " + " ".join(w[0] for w in words))
        return out
    if lang and lang != lang_code:
        out["verdict"] = "redo"
        out["notes"].append(f"speech sounds like '{lang}', the script is '{lang_code}'")

    script, owner, idx, ok, extra = match_lines(lines, words)
    speech = []
    for i, (shot_id, text) in enumerate(lines):
        ids = [k for k in range(len(script)) if owner[k] == i]
        shot = next(s for s in shots if s["id"] == shot_id)
        row = {"shot": shot_id, "speaker": shot.get("speaker"), "line": text,
               "match": round(sum(ok[k] for k in ids) / max(len(ids), 1), 2)}
        got = [words[idx[k]] for k in ids if idx[k] is not None]
        row["heard"] = " ".join(g[0] for g in got)
        if got:
            a, b = min(g[1] for g in got), max(g[2] for g in got)
            row["start"], row["end"] = a, b
            seg = x[int(a * SR):int(min(b + 0.1, dur) * SR)]
            speech.append(seg)
            hz, want = pitch_hz(seg), expected_voice(series["characters"].get(shot.get("speaker"), {}))
            if hz:
                row["pitch_hz"] = round(hz)
                row["voice"] = "high" if hz >= PITCH_SPLIT else "low"
                if want:
                    row["voice_ok"] = row["voice"] == want
                    if not row["voice_ok"]:
                        out["notes"].append(f"shot {shot_id}: a {row['voice']} voice says {shot['speaker']}'s line (expected {want})")
                        out["verdict"] = "redo"
            if bounds:
                k = [s["id"] for s in shots].index(shot_id)
                inside = max(0.0, min(b, bounds[k + 1]) - max(a, bounds[k])) / max(b - a, 0.01)
                row["inside_its_shot"] = round(inside, 2)
                if inside < 0.5:
                    out["notes"].append(f"shot {shot_id}: the line is mostly spoken outside its own shot")
                elif a < bounds[k] - 0.15:
                    out["notes"].append(f"shot {shot_id}: the line starts {bounds[k] - a:.2f} s before the cut to this shot")
        row["captions"] = captions_for(text, ids, idx, words, dur)
        if row["match"] < 0.6 or not got:
            out["verdict"] = "redo"
            out["notes"].append(f"shot {shot_id}: line not heard as written" if got else f"shot {shot_id}: line not heard at all")
        out["lines"].append(row)
    caps = sorted((c for row in out["lines"] for c in row["captions"]), key=lambda c: c["start"])
    for a, b in zip(caps, caps[1:]):
        if a["end"] > b["start"] - 0.04:
            a["end"] = round(max(a["start"] + 0.3, b["start"] - 0.04), 2)
    if extra:
        out["notes"].append("extra words heard: " + " ".join(extra))
    if speech:
        np = need("numpy", "numpy")
        out["speech_level_db"] = round(level_db(np.concatenate(speech)), 1)
    if "whisper" in texts and "gigaam" in texts and split_words(texts["whisper"]) != split_words(texts["gigaam"]):
        out["notes"].append("the two recognizers heard different words: listen to this clip yourself")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episode")
    ap.add_argument("--clips", required=True)
    ap.add_argument("--engine")
    ap.add_argument("--models", default=str(HERE / "models"))
    ap.add_argument("--out")
    a = ap.parse_args()

    series, tools, ep = P.load(HERE / "series.json"), P.load(HERE / "tools.json"), P.load(a.episode)
    series = P.with_story_cast(series, ep)
    errs = P.validate(series, ep)
    if errs:
        sys.exit("Fix these first:\n- " + "\n- ".join(errs))
    key = a.engine or tools["default_engine"]
    if key not in tools["engines"]:
        sys.exit(f"engine '{key}' is not in tools.json. Options: {', '.join(tools['engines'])}")
    seqs = P.sequences(ep["shots"], tools["engines"][key], tools["max_shots_per_clip"])
    clips_dir = Path(a.clips).resolve()
    if not clips_dir.is_dir():
        sys.exit(f"clips folder not found: {clips_dir}")
    lang_code = LANG_CODES.get(series["language"].lower())
    if not lang_code:
        sys.exit(f"series.language '{series['language']}' is not in LANG_CODES at the top of speech_check.py; add its code there")
    giga, whisper = find_models(a.models)
    if not whisper and not (giga and lang_code == "ru"):
        sys.exit(f"No usable speech model under {a.models}. See the top of this file for the two downloads.")
    ears = Ears(giga, whisper, lang_code)

    report = {"episode": str(a.episode), "engine": key, "language": series["language"], "clips": {}}
    missing = []
    with tempfile.TemporaryDirectory() as tmp:
        for n, q in enumerate(seqs, 1):
            stem = f"ep{ep['episode']:02d}_seq{n:02d}"
            clip = find_clip(clips_dir, stem)
            if clip is None:
                missing.append(stem)
                continue
            report["clips"][str(n)] = check_clip(n, clip, q, series, ears, lang_code, Path(tmp))
    out = Path(a.out).resolve() if a.out else HERE / "out" / f"{Path(a.episode).stem}_{key}" / "speech.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    redo = 0
    for n, c in report["clips"].items():
        heard = " | ".join(f"{k}: {v}" for k, v in c.get("heard", {}).items()) or "-"
        print(f"\nclip {int(n):02d}  {c['file']}  {c['duration']:.2f} s  language heard: {c.get('language_heard') or '-'}  "
              f"cuts at {c['cuts']} (planned {c['cuts_planned']})  ->  {c['verdict'].upper()}")
        print(f"  heard  {heard}")
        for r in c["lines"]:
            when = f"{r['start']:.2f}-{r['end']:.2f} s" if "start" in r else "not found"
            voice = f"{r['pitch_hz']} Hz {r['voice']}" + ("" if r.get("voice_ok", True) else " (WRONG VOICE)") if "pitch_hz" in r else "-"
            print(f"  shot {r['shot']:>2}  {r['speaker'] or '-':<10} match {r['match']:>4.0%}  {when:<16} voice {voice:<14} {r['line']}")
        for note in c["notes"]:
            print(f"  note: {note}")
        redo += c["verdict"] == "redo"
    levels = [c["speech_level_db"] for c in report["clips"].values() if "speech_level_db" in c]
    if len(levels) > 1 and max(levels) - min(levels) > 3:
        print(f"\nDialogue volume differs by {max(levels) - min(levels):.1f} dB between clips; assemble.py --speech evens it out.")
    voices = {}
    for c in report["clips"].values():
        for r in c["lines"]:
            if "pitch_hz" in r and r["speaker"]:
                voices.setdefault(r["speaker"], []).append(r["pitch_hz"])
    for who, hz in voices.items():
        if len(hz) > 1 and max(hz) / min(hz) > 1.2:
            print(f"{who}: voice pitch moves between {min(hz)} and {max(hz)} Hz across lines "
                  f"(median {statistics.median(hz):.0f}); listen whether it is still the same voice.")
    print(f"\nWrote {out}")
    if missing:
        print(f"{len(missing)} clips not found in {clips_dir}: {', '.join(missing)}")
    if redo:
        print(f"{redo} clip(s) to generate again.")
    sys.exit(1 if redo or missing else 0)


if __name__ == "__main__":
    main()
