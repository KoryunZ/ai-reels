#!/usr/bin/env python3
"""Make the finished video for one approved story, with no clicks:

  1. a reference sheet for every character (Nano Banana)
  2. every clip (Omni Flash) with those sheets attached
  3. the speech check; clips that fail it are generated again (up to --retries times)
  4. assembly with captions on the real speech

  python3 produce.py stories/2026-12-18-1/story.json --max-usd 12

Everything goes next to the story: refs/, clips/, speech.json, report.json and <title>.mp4.
Run it again after a stop and it continues: finished sheets and passed clips are kept.
The cost of each call is estimated before it is made, and no call is made that would pass --max-usd.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemini as G      # noqa: E402
import pipeline as P    # noqa: E402

ENGINE = "gemini_api"


def log(msg):
    print(msg, flush=True)


def load_story(path):
    series = P.load(HERE / "series.json")
    ep = P.load(path)
    merged = P.with_story_cast({**series, "characters": {}, "locations": {}}, ep)
    errs = P.validate(merged, ep)
    if errs:
        sys.exit("The story breaks these rules:\n- " + "\n- ".join(errs))
    return merged, ep


def plan(merged, ep):
    tools = P.load(HERE / "tools.json")
    engine = tools["engines"][ENGINE]
    return engine, P.sequences(ep["shots"], engine, tools["max_shots_per_clip"])


def sheets(merged, ep, folder, spend):
    out = {}
    used = list(dict.fromkeys(k for s in ep["shots"] for k in s.get("characters", [])))
    for key in used:
        dest = folder / "refs" / f"{key}_sheet.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            log(f"  sheet: {merged['characters'][key]['name']}")
            G.image(P.sheet_prompt(merged["characters"][key], merged), dest, aspect="16:9", spend=spend)
        out[key] = dest
    return out


def clip_prompt(seq, merged, engine):
    used = list(dict.fromkeys(k for s in seq for k in s.get("characters", [])))
    names = [merged["characters"][k]["name"] for k in used]
    head = ""
    if names:
        head = "The attached images are reference sheets: " + "; ".join(
            f"image {i} is {n}" for i, n in enumerate(names, 1)) + ".\n"
    return head + P.video_prompt(seq, merged, engine), used


def make_clip(n, seq, merged, engine, folder, refs, spend, resolution):
    dest = folder / "clips" / f"ep01_seq{n:02d}.mp4"
    dest.parent.mkdir(parents=True, exist_ok=True)
    prompt, used = clip_prompt(seq, merged, engine)
    seconds = P.gen_seconds(seq, engine)
    tmp = dest.with_suffix(".part.mp4")
    log(f"  clip {n:02d}: shots {[s['id'] for s in seq]}, {seconds} s, {', '.join(used) or 'no cast'}")
    G.video(prompt, tmp, seconds, refs=[refs[k] for k in used], aspect=merged["aspect"],
            resolution=resolution, spend=spend)
    tmp.replace(dest)
    return dest


def models_dir():
    d = Path(os.environ.get("SPEECH_MODELS", HERE / "models"))
    return d if d.is_dir() and any(d.iterdir()) else None


def speech_check(story, folder):
    md = models_dir()
    if md is None:
        log("  speech check skipped: no speech models (see README)")
        return None
    out = folder / "speech.json"
    r = subprocess.run([sys.executable, str(HERE / "speech_check.py"), str(story), "--clips", str(folder / "clips"),
                        "--engine", ENGINE, "--models", str(md), "--out", str(out)], capture_output=True, text=True)
    print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if "sandbox" not in l), flush=True)
    return P.load(out) if out.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("story")
    ap.add_argument("--max-usd", type=float, default=float(os.environ.get("MAX_USD", 12)))
    ap.add_argument("--retries", type=int, default=2, help="how many times a clip that fails the speech check is made again")
    ap.add_argument("--resolution", default=os.environ.get("VIDEO_RESOLUTION", "720p"), choices=["360p", "720p", "1080p"])
    a = ap.parse_args()

    story = Path(a.story).resolve()
    folder = story.parent
    merged, ep = load_story(story)
    engine, seqs = plan(merged, ep)
    est = sum(P.gen_seconds(q, engine) for q in seqs) * G.PRICES["video"][a.resolution]
    log(f"«{ep['title']}»: {len(ep['shots'])} shots in {len(seqs)} clips; one pass about ${est:.2f} "
        f"at {a.resolution}, cap ${a.max_usd:.2f}" + (" (mock: no real calls)" if G.mock_mode() else ""))
    spend = G.Spend(a.max_usd)
    report = {"story": str(story), "clips": {}, "status": "running"}

    def finish(status, **extra):
        report.update(status=status, spent_usd=round(spend.total, 2), calls=spend.items, **extra)
        (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"{status}: spent about ${spend.total:.2f}")

    try:
        log("1. character sheets")
        refs = sheets(merged, ep, folder, spend)
        log("2. clips")
        for n, seq in enumerate(seqs, 1):
            if (folder / "clips" / f"ep01_seq{n:02d}.mp4").exists():     # made in an earlier run
                continue
            make_clip(n, seq, merged, engine, folder, refs, spend, a.resolution)
        log("3. speech check")
        heard = speech_check(story, folder)
        for attempt in range(a.retries):
            if not heard:
                break
            redo = [int(n) for n, c in heard["clips"].items() if c["verdict"] == "redo"]
            if not redo:
                break
            log(f"  again, try {attempt + 2}: clips {redo}")
            for n in redo:
                for note in heard["clips"][str(n)]["notes"]:
                    log(f"    clip {n:02d}: {note}")
                make_clip(n, seqs[n - 1], merged, engine, folder, refs, spend, a.resolution)
            heard = speech_check(story, folder)
        failing = [int(n) for n, c in (heard or {}).get("clips", {}).items() if c["verdict"] == "redo"]
        log("4. assemble")
        title = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in ep["title"]).strip() or "episode"
        out = folder / f"{title}.mp4"
        cmd = [sys.executable, str(HERE / "assemble.py"), str(story), "--clips", str(folder / "clips"),
               "--engine", ENGINE, "--out", str(out)]
        if heard:
            cmd += ["--speech", str(folder / "speech.json")]
        music = HERE / "music"
        if music.is_dir():
            tracks = sorted(music.glob("*.mp3"))
            if tracks:
                cmd += ["--music", str(tracks[hash(ep["title"]) % len(tracks)])]
        subprocess.run(cmd, check=True)
        finish("done" if not failing else "done_with_warnings", video=str(out), still_failing=failing,
               speech_checked=heard is not None)
    except G.GeminiError as e:
        finish("stopped", error=str(e))
        sys.exit(f"Stopped: {e}")
    except subprocess.CalledProcessError as e:
        finish("stopped", error=f"assembly failed: {e}")
        sys.exit("Stopped: assembly failed")


if __name__ == "__main__":
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not installed")
    main()
