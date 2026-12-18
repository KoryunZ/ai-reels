#!/usr/bin/env python3
"""Assemble an episode from generated clips with ffmpeg: order, trim, captions, optional music.

Usage:
  python3 assemble.py episodes/ep01.json --clips clips/     # real clips, named as in the run sheet
  python3 assemble.py episodes/ep01.json --demo             # placeholder clips: preview rhythm and captions

Options:
  --engine NAME    the video tool the clips were made for (default from tools.json);
                   it decides how the shots map to clips, so use the same one as for the run sheet
  --music FILE     one track laid quietly under the whole episode (--music-volume 0.16 by default)
  --edits FILE     optional JSON, e.g. {"3": {"start": 0.4}} skips the first 0.4 s of clip 3,
                   {"3": {"start": 0.4, "duration": 5.5}} also sets how much of it to keep
  --speech FILE    the speech.json written by speech_check.py: captions then follow the real speech,
                   a clip is not cut before its last word, and the dialogue volume is evened out between clips
  --out FILE       output file (default out/<title>_epNN.mp4)
  --no-captions    leave the picture clean

Needs ffmpeg and ffprobe. Reads series.json and tools.json from this folder. Sends nothing anywhere.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as P  # noqa: E402

SIZES = {"9:16": (1080, 1920), "16:9": (1920, 1080), "1:1": (1080, 1080)}
FPS = 30
CAPTION_DEFAULTS = {"font_file": "fonts/Unbounded-Light.ttf", "font_name": "Unbounded Light", "size": 70,
                    "lowercase": True, "strip_final_period": True, "bottom_margin_pct": 22}
EXTS = (".mp4", ".mov", ".webm", ".mkv", ".m4v")
SPEECH_DB = -20.0   # level the spoken parts of every clip are brought to (RMS, dBFS) when --speech is given


def run(cmd, cwd=None):
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    if r.returncode != 0:
        sys.exit("ffmpeg failed:\n" + r.stderr[-2000:])
    return r


def probe(path):
    """Returns: seconds of picture, has sound, frame rate, seconds of sound."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,r_frame_rate,duration",
                        "-of", "json", str(path)], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"cannot read {path}")
    info = json.loads(r.stdout)
    by_kind = {s["codec_type"]: s for s in reversed(info.get("streams", []))}
    if "video" not in by_kind:
        sys.exit(f"{path} has no video")
    whole = float(info["format"]["duration"])

    def length(kind):
        try:
            return float(by_kind[kind]["duration"])
        except (KeyError, ValueError):
            return whole

    num, _, den = by_kind["video"].get("r_frame_rate", "0/1").partition("/")
    rate = float(num) / float(den or 1) if float(den or 1) else 0.0
    return length("video"), "audio" in by_kind, rate, length("audio") if "audio" in by_kind else 0.0


def leading_silence(path):
    """Generated clips often open with a few hundredths of a second of dead-silent audio; at a join that is a tiny hole.
    Returns how much of it to skip (at most 0.08 s)."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-t", "0.3", "-i", str(path), "-vn",
                        "-af", "silencedetect=noise=-70dB:d=0.005", "-f", "null", "-"], capture_output=True, text=True)
    starts = re.findall(r"silence_start: (-?[0-9.]+)", r.stderr)
    ends = re.findall(r"silence_end: ([0-9.]+)", r.stderr)
    if starts and float(starts[0]) <= 0.001:
        return min(float(ends[0]) if ends else 0.08, 0.08)
    return 0.0


def find_clip(folder, stem):
    return next((folder / (stem + e) for e in EXTS if (folder / (stem + e)).exists()), None)


# ---------- placeholder clips for --demo ----------

def make_demo_clips(folder, ep, series, seqs, eng, font):
    colours = ["0x2f3b52", "0x4a3f35", "0x35504a", "0x503548", "0x3d3d3d"]
    locs = list(series["locations"])
    for n, q in enumerate(seqs, 1):
        dur = P.gen_seconds(q, eng)
        colour = colours[locs.index(q[0]["location"]) % len(colours)]
        ids = " ".join(str(s["id"]) for s in q)
        place = series["locations"][q[0]["location"]]["name"]
        label = (f"drawtext=fontfile={font}:text='PLACEHOLDER':fontcolor=white@0.45:fontsize=30:x=(w-tw)/2:y=h*0.30,"
                 f"drawtext=fontfile={font}:text='clip {n:02d}':fontcolor=white:fontsize=72:x=(w-tw)/2:y=h*0.36,"
                 f"drawtext=fontfile={font}:text='shots {ids}':fontcolor=white@0.8:fontsize=40:x=(w-tw)/2:y=h*0.45,"
                 f"drawtext=fontfile={font}:text='{place}':fontcolor=white@0.6:fontsize=30:x=(w-tw)/2:y=h*0.51")
        run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c={colour}:s=720x1280:r={FPS}:d={dur}",
             "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-vf", label, "-shortest",
             "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-pix_fmt", "yuv420p", "-c:a", "aac",
             str(folder / f"ep{ep['episode']:02d}_seq{n:02d}.mp4")])


# ---------- plan: which part of which clip, and when each caption shows ----------

def build_plan(ep, seqs, clips_dir, edits, speech=None):
    items, missing, t = [], [], 0.0
    for n, q in enumerate(seqs, 1):
        stem = f"ep{ep['episode']:02d}_seq{n:02d}"
        clip = find_clip(clips_dir, stem)
        if clip is None:
            missing.append(stem)
            continue
        dur, has_audio, rate, sound = probe(clip)
        need = sum(s["seconds"] for s in q)
        e = edits.get(str(n), {})
        heard = (speech or {}).get("clips", {}).get(str(n))
        rows = {r["shot"]: r for r in heard["lines"]} if heard else {}
        start = float(e.get("start", 0))
        use = min(float(e.get("duration", need)), dur - start)
        last_word = max((r["end"] for r in rows.values() if "end" in r), default=None)
        if last_word is not None and "duration" not in e:
            use = max(use, min(dur - start, last_word + 0.45 - start))   # never cut a clip before its last word
        if use < 0.3:
            sys.exit(f"{clip.name}: nothing left after start={start} (clip is {dur:.2f} s)")
        scale, off, caps, by_plan = use / need, 0.0, [], []
        for s in q:
            if s.get("line"):
                spoken = rows.get(s["id"], {}).get("captions")
                if spoken:      # where the line was really said
                    for c in spoken:
                        a, b = t + max(c["start"] - start, 0.0), t + min(c["end"] - start, use)
                        if b - a > 0.3:
                            caps.append((a, b, c["text"]))
                else:           # where the script planned it
                    a, b = t + off * scale + 0.08, t + (off + s["seconds"]) * scale - 0.08
                    if b - a > 0.3:
                        caps.append((a, b, s["line"]))
                    if heard:
                        by_plan.append(s["id"])
            off += s["seconds"]
        caps.sort()
        items.append({"n": n, "clip": clip, "start": start, "use": use, "need": need, "audio": has_audio,
                      "caps": caps, "shots": [s["id"] for s in q], "gain": None, "by_plan": by_plan, "rate": rate,
                      "speech_db": (heard or {}).get("speech_level_db"), "peak_db": (heard or {}).get("peak_db", 0.0),
                      # the sound of a generated clip often runs a few hundredths of a second behind its picture
                      # and opens with that much dead silence: skip it, but never more than the sound has to spare
                      "lead": min(leading_silence(clip), max(sound - start - use, 0.0)) if has_audio and start == 0 else 0.0})
        t += use
    # dialogue volume: bring the spoken parts of each clip to one level, never past -1 dB peak;
    # clips without speech follow the typical change so the room sound stays in step
    gains = []
    for it in items:
        if it["speech_db"] is not None:
            it["gain"] = min(max(-12.0, min(12.0, SPEECH_DB - it["speech_db"])), -1.0 - it["peak_db"])
            gains.append(it["gain"])
    typical = sorted(gains)[len(gains) // 2] if gains else 0.0
    for it in items:
        if it["gain"] is None:
            it["gain"] = typical if speech else 0.0
    return items, missing, t


# ---------- captions ----------

def ass_time(t):
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def caption_text(text, cfg):
    text = text.strip()
    if cfg["strip_final_period"] and text.endswith(".") and not text.endswith(".."):
        text = text[:-1]
    if cfg["lowercase"]:
        text = text.lower()
    return text.replace("{", "(").replace("}", ")").replace("\n", "\\N")


def write_ass(path, items, cfg, size):
    w, h = size
    side, bottom = int(w * 0.09), int(h * cfg["bottom_margin_pct"] / 100)
    head = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {w}\nPlayResY: {h}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Cap,{cfg['font_name']},{cfg['size']},&H00FFFFFF,&H00FFFFFF,&H78000000,&H96000000,0,0,0,0,"
        f"100,100,0,0,1,1.0,1.6,2,{side},{side},{bottom},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    rows = [f"Dialogue: 0,{ass_time(a)},{ass_time(b)},Cap,,0,0,0,,{caption_text(text, cfg)}"
            for it in items for a, b, text in it["caps"]]
    path.write_text(head + "\n".join(rows) + "\n", encoding="utf-8")


# ---------- the one ffmpeg pass ----------

def output_fps(items):
    """Keep the clips' own frame rate when they all share a usual one (no doubled frames); otherwise 30."""
    rates = {round(it["rate"], 2) for it in items}
    return int(rates.pop()) if len(rates) == 1 and rates <= {24.0, 25.0, 30.0, 50.0, 60.0} else FPS


def assemble(items, total, size, work, out, captions, music, music_volume=0.16):
    w, h = size
    fps = output_fps(items)
    cmd, graph, pads = ["ffmpeg", "-y", "-v", "error"], [], []
    for i, it in enumerate(items):
        cmd += ["-i", str(it["clip"])]
        graph.append(f"[{i}:v]trim=start={it['start']:.3f}:duration={it['use']:.3f},setpts=PTS-STARTPTS,"
                     f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},fps={fps},"
                     f"format=yuv420p,setsar=1[v{i}]")
        if it["audio"]:
            graph.append(f"[{i}:a]atrim=start={it['start'] + it['lead']:.3f}:duration={it['use']:.3f},asetpts=PTS-STARTPTS,"
                         f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                         f"apad=whole_dur={it['use']:.3f},atrim=duration={it['use']:.3f},volume={it['gain']:.2f}dB,"
                         f"afade=t=in:d=0.008,afade=t=out:st={max(it['use'] - 0.008, 0):.3f}:d=0.008[a{i}]")
        else:
            graph.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={it['use']:.3f}[a{i}]")
        pads.append(f"[v{i}][a{i}]")
    graph.append("".join(pads) + f"concat=n={len(items)}:v=1:a=1[vc][ac]")
    vout, aout = "[vc]", "[ac]"
    if captions:
        graph.append("[vc]subtitles=filename=caps.ass:fontsdir=fonts[vs]")
        vout = "[vs]"
    if music:
        cmd += ["-stream_loop", "-1", "-i", str(music)]
        fade = max(total - 1.5, 0)
        graph.append(f"[{len(items)}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,volume={music_volume:g},"
                     f"atrim=duration={total:.3f},afade=t=out:st={fade:.3f}:d=1.5[m]")
        graph.append("[ac][m]amix=inputs=2:duration=first:normalize=0[am]")
        aout = "[am]"
    (work / "graph.txt").write_text(";\n".join(graph), encoding="utf-8")
    cmd += ["-filter_complex_script", "graph.txt", "-map", vout, "-map", aout,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(fps),
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-t", f"{total:.3f}", str(out)]
    run(cmd, cwd=work)


def check_sheet(video, items, out):
    """One still per caption (or per clip when there are no captions), tiled, for a quick look without playing the video."""
    times = [(a + b) / 2 for it in items for a, b, _ in it["caps"]]
    if not times:
        t, times = 0.0, []
        for it in items:
            times.append(t + it["use"] / 2)
            t += it["use"]
    times = times[:20]
    with tempfile.TemporaryDirectory() as d:
        for k, t in enumerate(times):
            run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                 "-vf", "scale=360:-2", str(Path(d) / f"f{k:02d}.jpg")])
        cols = min(len(times), 5)
        rows = -(-len(times) // cols)
        run(["ffmpeg", "-y", "-v", "error", "-framerate", "1", "-i", str(Path(d) / "f%02d.jpg"),
             "-vf", f"tile={cols}x{rows}", "-frames:v", "1", "-update", "1", str(out)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episode")
    ap.add_argument("--clips")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--engine")
    ap.add_argument("--music")
    ap.add_argument("--music-volume", type=float, default=0.16)
    ap.add_argument("--edits")
    ap.add_argument("--speech")
    ap.add_argument("--out")
    ap.add_argument("--no-captions", action="store_true")
    a = ap.parse_args()
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"{tool} is not installed")
    if bool(a.clips) == bool(a.demo):
        sys.exit("give either --clips FOLDER or --demo")

    series, tools, ep = P.load(HERE / "series.json"), P.load(HERE / "tools.json"), P.load(a.episode)
    series = P.with_story_cast(series, ep)
    errs = P.validate(series, ep)
    if errs:
        sys.exit("Fix these first:\n- " + "\n- ".join(errs))
    key = a.engine or tools["default_engine"]
    if key not in tools["engines"]:
        sys.exit(f"engine '{key}' is not in tools.json. Options: {', '.join(tools['engines'])}")
    eng = tools["engines"][key]
    seqs = P.sequences(ep["shots"], eng, tools["max_shots_per_clip"])
    cfg = {**CAPTION_DEFAULTS, **series.get("captions", {})}
    font = HERE / cfg["font_file"]
    if not font.exists():
        sys.exit(f"caption font not found: {font}")
    size = SIZES[series["aspect"]]
    edits = P.load(a.edits) if a.edits else {}
    speech = P.load(a.speech) if a.speech else None
    if speech and speech.get("engine") != key:
        sys.exit(f"{a.speech} was made for engine '{speech.get('engine')}', this run uses '{key}'")
    music = Path(a.music).resolve() if a.music else None
    if music and not music.exists():
        sys.exit(f"music file not found: {music}")

    tag = "_demo" if a.demo else ""
    base = series["title"] if ep.get("standalone") else f"{series['title']}_ep{ep['episode']:02d}"
    out = Path(a.out).resolve() if a.out else HERE / "out" / f"{base}{tag}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "fonts").mkdir()
        shutil.copy(font, work / "fonts" / font.name)
        if a.demo:
            clips_dir = work / "clips"
            clips_dir.mkdir()
            make_demo_clips(clips_dir, ep, series, seqs, eng, font)
        else:
            clips_dir = Path(a.clips).resolve()
            if not clips_dir.is_dir():
                sys.exit(f"clips folder not found: {clips_dir}")
        items, missing, total = build_plan(ep, seqs, clips_dir, edits, speech)
        if missing:
            sys.exit(f"{len(missing)} of {len(seqs)} clips are missing in {clips_dir}:\n- " + "\n- ".join(missing)
                     + "\nName each clip as in the run sheet.")
        write_ass(work / "caps.ass", items, cfg, size)
        assemble(items, total, size, work, out, not a.no_captions, music, a.music_volume)
    sheet = out.with_name(out.stem + "_check.jpg")
    check_sheet(out, items, sheet)

    final = max(probe(out)[0], probe(out)[3])
    print(f"Wrote {out}  ({final:.1f} s, {size[0]}x{size[1]}, {len(items)} clips, "
          f"{sum(len(it['caps']) for it in items)} captions{', music' if music else ''})")
    print(f"Wrote {sheet}")
    if speech:
        print("  captions follow the speech check; dialogue volume evened out: "
              + ", ".join(f"clip {it['n']:02d} {it['gain']:+.1f} dB" for it in items))
    for it in items:
        if it["by_plan"]:
            print(f"  note: clip {it['n']:02d}: the line of shot {', '.join(map(str, it['by_plan']))} was not found in the sound; "
                  "its caption sits where the script planned it")
        if it["use"] < it["need"] - 0.05:
            print(f"  note: clip {it['n']:02d} (shots {', '.join(map(str, it['shots']))}) gave {it['use']:.2f} s of the {it['need']:g} s planned")
        if not it["audio"]:
            print(f"  note: clip {it['n']:02d} has no sound; silence was used")


if __name__ == "__main__":
    main()
