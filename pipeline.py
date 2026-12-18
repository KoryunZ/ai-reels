#!/usr/bin/env python3
"""Drama pipeline: episode file -> run sheet, captions.srt and a cost estimate (standard library only).

Usage:
  python3 pipeline.py episodes/ep01.json                    # default engine from tools.json
  python3 pipeline.py episodes/ep01.json --engine flow_omni  # another video tool
  python3 pipeline.py episodes/ep01.json --compare           # cost table for every engine, nothing written

Reads series.json and tools.json from the folder this script is in.
It sends nothing anywhere and needs no keys: every prompt it writes is pasted by hand
into the tool you subscribed to.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHOT_TYPES = {"wide", "two-shot", "group", "single", "close-up", "insert"}
ASPECTS = {"9:16", "16:9", "1:1"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def with_story_cast(series, ep):
    """A story file may bring its own title, look, characters and locations. They override the shared ones,
    so every story can have a completely different cast while the caption style and defaults stay in series.json."""
    merged = dict(series)
    for key in ("language", "aspect", "style", "caption_style", "captions"):
        if key in ep:
            merged[key] = ep[key]
    if "characters" in ep or "locations" in ep:      # a stand-alone story: its title is the title
        ep["standalone"] = True
        merged["title"] = ep.get("title", merged.get("title", "story"))
    for key, suffix in (("characters", "sheet"), ("locations", "plate")):
        merged[key] = {**series.get(key, {}), **ep.get(key, {})}
        for name, item in merged[key].items():
            item.setdefault("ref_image", f"refs/{name}_{suffix}.png")
    ep.setdefault("episode", 1)
    ep.setdefault("title", merged.get("title", "story"))
    return merged


# ---------- checks ----------

def validate(series, ep):
    errs = []
    chars = series.get("characters", {})
    locs = series.get("locations", {})
    if series.get("aspect") not in ASPECTS:
        errs.append(f"series.aspect must be one of {sorted(ASPECTS)}")
    shots = ep.get("shots") or []
    if not shots:
        errs.append("episode has no shots")
    seen = set()
    for s in shots:
        sid = s.get("id", "?")
        if sid in seen:
            errs.append(f"shot {sid}: id used twice")
        seen.add(sid)
        if s.get("location") not in locs:
            errs.append(f"shot {sid}: unknown location '{s.get('location')}'")
        if s.get("type") not in SHOT_TYPES:
            errs.append(f"shot {sid}: type must be one of {sorted(SHOT_TYPES)}")
        for c in s.get("characters", []):
            if c not in chars:
                errs.append(f"shot {sid}: unknown character '{c}'")
        if not isinstance(s.get("seconds"), (int, float)) or s["seconds"] <= 0:
            errs.append(f"shot {sid}: seconds must be a positive number")
        if not str(s.get("action", "")).strip():
            errs.append(f"shot {sid}: action is empty")
        speaker, line = s.get("speaker"), str(s.get("line", "")).strip()
        if speaker:
            if speaker not in chars:
                errs.append(f"shot {sid}: unknown speaker '{speaker}'")
            elif speaker not in s.get("characters", []):
                errs.append(f"shot {sid}: speaker '{speaker}' is not on screen (lip sync needs the speaker in the shot)")
            if not line:
                errs.append(f"shot {sid}: speaker without a line")
        elif line:
            errs.append(f"shot {sid}: line without a speaker")
    return errs


# ---------- grouping shots into generations ----------

def sequences(shots, engine, max_shots):
    """Consecutive shots are generated together while they share a location and fit the tool's limits.
    Tools that take only a start frame (no reference images) cannot introduce a face
    that is not in that frame, so a new character starts a new sequence and inserts are generated alone."""
    limit = engine["max_seconds"]
    seqs, cur = [], []
    for s in shots:
        if s["seconds"] > limit:
            sys.exit(f"shot {s['id']} is {s['seconds']} s, longer than {engine['label']} allows ({limit} s). Split the shot.")
        if cur:
            total = sum(x["seconds"] for x in cur)
            start_only = not engine.get("refs")
            new_face = start_only and not set(s.get("characters", [])) <= set(cur[0].get("characters", []))
            lone_insert = start_only and "insert" in (s["type"], cur[0]["type"])
            cast = {k for x in cur + [s] for k in x.get("characters", [])}
            too_many = bool(engine.get("max_characters")) and len(cast) > engine["max_characters"]
            if (s["location"] != cur[0]["location"] or len(cur) >= max_shots
                    or total + s["seconds"] > limit or new_face or lone_insert or too_many):
                seqs.append(cur)
                cur = []
        cur.append(s)
    if cur:
        seqs.append(cur)
    return seqs


def gen_seconds(seq, engine):
    """Length to ask the tool for: the planned length, raised to what the tool allows."""
    need = sum(s["seconds"] for s in seq)
    if "durations" in engine:
        return next((d for d in engine["durations"] if d >= need), engine["durations"][-1])
    return max(math.ceil(need), engine.get("min_seconds", 1))


# ---------- cost ----------

def cost_rows(shots, tools):
    rows = []
    for key, eng in tools["engines"].items():
        seqs = sequences(shots, eng, tools["max_shots_per_clip"])
        secs = [gen_seconds(q, eng) for q in seqs]
        for c in eng["costs"]:
            if "per_second" in c:
                lo, hi = (sum(secs) * r for r in c["per_second"])
            else:
                lo, hi = (len(secs) * r for r in c["per_clip"])
            lo, hi = math.ceil(lo), math.ceil(hi)
            plans = []
            for p in eng["plans"]:
                a, b = p["credits"] // hi, p["credits"] // lo
                plans.append(f"{p['name']} ${p['usd']:.2f}: {a if a == b else f'{a} to {b}'}")
            rows.append({
                "engine": key, "label": eng["label"], "mode": c["mode"], "clips": len(secs), "seconds": sum(secs),
                "credits": f"{lo}" if lo == hi else f"{lo} to {hi}",
                "basis": "listed rate" if c.get("verified") else "estimate",
                "plans": "; ".join(plans),
            })
    return rows


def cost_table(shots, tools):
    out = ["| Tool | Mode | Clips | Generated seconds | Credits for one full pass | Basis | Full passes a month by plan |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in cost_rows(shots, tools):
        out.append(f"| {r['label']} | {r['mode']} | {r['clips']} | {r['seconds']} | {r['credits']} | {r['basis']} | {r['plans']} |")
    return "\n".join(out)


# ---------- prompts ----------

def cast_line(c):
    return f"{c['name']}: {c['look']}; wearing {c['outfit']}; voice: {c['voice']}"


def sheet_prompt(c, series):
    return (f"Character reference sheet, photorealistic: {c['look']}, wearing {c['outfit']}. "
            "Four views on one plain light-grey background: face close-up, front full body, three-quarter full body, side profile. "
            "The same person and the same clothes in every view, neutral expression, soft even studio light. No text.")


def plate_prompt(loc, series):
    return (f"{series['style']}. Vertical {series['aspect']} still. Empty location plate: {loc['look']}. "
            "No main characters in frame, no readable text or logos.")


def frame_prompt(seq, series):
    first = seq[0]
    chars, loc = series["characters"], series["locations"][first["location"]]
    who = "; ".join(f"{chars[k]['name']} ({chars[k]['look']}; {chars[k]['outfit']})" for k in first.get("characters", []))
    people = (f" In frame: {who}. Match the attached character sheets exactly: same faces, hair and clothes."
              if who else " No main characters in frame.")
    return (f"{series['style']}. Vertical {series['aspect']} still frame. Location: {loc['look']}. "
            f"{first['type'].capitalize()} shot: {first['action']}.{people} No text, no subtitles.")


def video_prompt(seq, series, engine):
    chars, loc = series["characters"], series["locations"][seq[0]["location"]]
    lines = [f"{series['style']}. Vertical {series['aspect']}. Location: {loc['look']}."]
    for n, s in enumerate(seq, 1):
        cam = f", {s['camera']}" if s.get("camera") else ""
        say = f" {chars[s['speaker']]['name']} says in {series['language']}: \"{s['line']}\"" if s.get("speaker") else ""
        label = f"Shot {n}" if len(seq) > 1 else "Shot"
        lines.append(f"{label} ({s['seconds']:g} s, {s['type']}{cam}): {s['action']}.{say}")
    used = list(dict.fromkeys(k for s in seq for k in s.get("characters", [])))
    if used:
        ref = "Match the attached reference images exactly. " if engine.get("refs") else "Keep every face and outfit exactly as in the first frame. "
        lines.append("Cast: " + " | ".join(cast_line(chars[k]) for k in used) + ". " + ref.strip())
    if len(seq) > 1:
        lines.append("Hard cuts between the shots, in this order.")
    if any(s.get("speaker") for s in seq):
        lines.append(f"Speech is in {series['language']} with accurate lip sync. Only the named character speaks in each shot; nobody else moves their lips.")
    else:
        lines.append("Nobody speaks.")
    lines.append("Audio: natural room tone of the location, no music. No subtitles, no on-screen text.")
    return "\n".join(lines)


# ---------- captions ----------

def stamp(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def srt(shots):
    out, t, n = [], 0.0, 0
    for s in shots:
        end = t + s["seconds"]
        if s.get("line"):
            n += 1
            out.append(f"{n}\n{stamp(t + 0.1)} --> {stamp(end - 0.1)}\n{s['line']}\n")
        t = end
    return "\n".join(out)


# ---------- run sheet ----------

def quote(text):
    return "\n".join("> " + ln for ln in text.split("\n"))


def run_sheet(series, tools, ep, key, ep_path="episodes/epNN.json"):
    eng = tools["engines"][key]
    shots = ep["shots"]
    chars, locs = series["characters"], series["locations"]
    seqs = sequences(shots, eng, tools["max_shots_per_clip"])
    total = sum(s["seconds"] for s in shots)
    name = series["title"] if ep.get("standalone") else f"{series['title']}, episode {ep['episode']} \"{ep['title']}\""
    md = [f"# Run sheet: {name}\n",
          f"Video tool: **{eng['label']}** | {len(shots)} shots, {total:g} s planned | {len(seqs)} generations | {series['aspect']}, {series['language']}\n",
          f"Speech check for this tool: {eng['russian']}\n",
          "## 1. Approve the script (human check 1)\n",
          f"Hook: {ep.get('hook', '')}\n\nCliffhanger: {ep.get('cliffhanger', '')}\n",
          "| Shot | Sec | Type | Location | What happens | Line |", "| --- | --- | --- | --- | --- | --- |"]
    for s in shots:
        line = f"{chars[s['speaker']]['name']}: {s['line']}" if s.get("speaker") else ""
        md.append(f"| {s['id']} | {s['seconds']:g} | {s['type']} | {locs[s['location']]['name']} | {s['action']} | {line} |")
    md.append("\n- [ ] Script approved. No generation before this box is ticked.\n")

    md.append("## 2. Series kit (once per series, reused in every episode)\n")
    md.append("Generate each image once in the image tool, approve it, and save it under the file name shown. These files are the references for every later step.\n")
    used_c = list(dict.fromkeys(k for s in shots for k in s.get("characters", [])))
    used_l = list(dict.fromkeys(s["location"] for s in shots))
    for k in used_c:
        md.append(f"**{chars[k]['name']}** ({chars[k]['role']}) -> `{chars[k]['ref_image']}`\n\n{quote(sheet_prompt(chars[k], series))}\n")
    for k in used_l:
        md.append(f"**{locs[k]['name']}** -> `{locs[k]['ref_image']}`\n\n{quote(plate_prompt(locs[k], series))}\n")

    md.append("## 3. Start frames (one per generation)\n")
    if eng.get("refs"):
        md.append("This tool takes reference images, so start frames are optional. Make one only for a sequence that keeps drifting.\n")
    else:
        md.append("This tool starts from one image, so each generation needs its start frame. Make it in the image tool with the character sheets and the location plate attached.\n")
    for n, q in enumerate(seqs, 1):
        ids = ", ".join(str(s["id"]) for s in q)
        md.append(f"**Frame {n:02d}** (shots {ids}) -> `frames/ep{ep['episode']:02d}_seq{n:02d}.png`\n\n{quote(frame_prompt(q, series))}\n")

    md.append("## 4. Video generations\n")
    for n, q in enumerate(seqs, 1):
        ids = ", ".join(str(s["id"]) for s in q)
        g, need = gen_seconds(q, eng), sum(s["seconds"] for s in q)
        md.append(f"### Generation {n:02d} (shots {ids}; {need:g} s needed) -> `clips/ep{ep['episode']:02d}_seq{n:02d}.mp4`\n")
        md += [f"- {step.format(gen=g)}" for step in eng["steps"]]
        if g > need:
            md.append(f"- The tool cannot make exactly {need:g} s: generate {g} s and trim in the edit.")
        md.append(f"\n{quote(video_prompt(q, series, eng))}\n")

    md.append("## 5. Assemble\n")
    md += ["Save every clip under the file name shown in section 4, all in one folder. Then either way works.\n",
           f"**A. Automatic (no editor).** The first command listens to every clip: are the scripted words there, in {series['language']}, in the right voice range, and at what second. It names the clips to generate again. The second puts the clips in order, trims them, burns in the captions on the real speech, evens out the dialogue volume and exports:\n",
           f"```\npython3 speech_check.py {ep_path} --clips <folder with the clips> --engine {key}\n"
           f"python3 assemble.py {ep_path} --clips <folder with the clips> --engine {key} --speech out/{Path(ep_path).stem}_{key}/speech.json\n```\n",
           "The first command needs its speech models once (see README). Without it, leave out `--speech`: the captions then sit where the script planned them. Add `--music track.mp3` for one track under the whole episode. If a clip starts late, add `--edits edits.json` with for example `{\"3\": {\"start\": 0.4}}`. Look at the `_check.jpg` it writes, then watch the video once with sound.\n",
           "**B. By hand in CapCut.**\n",
           "- [ ] Clips on the timeline in generation order; trim each shot to the seconds in the script table",
           "- [ ] Import `captions.srt` (written next to this file) and fix timing after trimming",
           f"- [ ] Caption style: {series['caption_style']}",
           "- [ ] One music track under the whole episode; the clips were generated without music so it does not jump at cuts",
           f"- [ ] Export {series['aspect']}, 1080p\n",
           "Either way: the first second shows the hook and the last shot holds on the cliffhanger.\n"]

    md.append("## 6. Quality gate (human check 2). Score 1 to 5\n")
    md += ["| Check | Score |", "| --- | --- |",
           "| Each face matches its character sheet in every shot | |",
           "| Clothes and hair stay the same inside each location | |",
           "| Lip sync on every speaking shot | |",
           "| Russian pronunciation and word stress | |",
           "| Each character keeps one voice across clips | |",
           "| Hands, eyes and background people look normal | |",
           "| No stray text or subtitles baked into the picture | |",
           "| Captions match the spoken lines, no typos | |",
           "| Would I post it (yes or no) | |\n",
           "If one shot fails, regenerate only that generation. If voices differ between clips, re-voice that character's lines with one fixed voice in a voice changer and keep the timing.\n"]

    md.append("## 7. Publish\n")
    md += ["- [ ] Posted with the platform's AI-generated content label",
           "- [ ] Episode number and series title in the caption",
           "- [ ] Reference images and final clips saved for the next episode\n"]

    md.append("## 8. What one full pass of this episode costs\n")
    md.append("A full pass means generating every sequence once. Plan for two or three attempts on the hard shots.\n")
    md.append(cost_table(shots, tools) + "\n")
    md.append(f"Rates checked {tools['checked']}. {tools['note']}\n")
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episode")
    ap.add_argument("--engine")
    ap.add_argument("--out", help="output folder (default: out/<episode file name>_<engine>)")
    ap.add_argument("--compare", action="store_true", help="print the cost table for every engine and stop")
    a = ap.parse_args()

    series, tools, ep = load(HERE / "series.json"), load(HERE / "tools.json"), load(a.episode)
    series = with_story_cast(series, ep)
    errs = validate(series, ep)
    if errs:
        print("Fix these first:\n- " + "\n- ".join(errs))
        sys.exit(1)
    if a.compare:
        print(cost_table(ep["shots"], tools))
        return
    key = a.engine or tools["default_engine"]
    if key not in tools["engines"]:
        sys.exit(f"engine '{key}' is not in tools.json. Options: {', '.join(tools['engines'])}")
    out = Path(a.out) if a.out else HERE / "out" / f"{Path(a.episode).stem}_{key}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_sheet.md").write_text(run_sheet(series, tools, ep, key, a.episode), encoding="utf-8")
    (out / "captions.srt").write_text(srt(ep["shots"]), encoding="utf-8")
    print(f"Wrote {out / 'run_sheet.md'} and {out / 'captions.srt'}")


if __name__ == "__main__":
    main()
