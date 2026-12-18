#!/usr/bin/env python3
"""Write a new stand-alone episode (its own cast, location and Russian lines) as a story file the kit can run.

  python3 write_story.py                       # the model picks the theme
  python3 write_story.py --theme "a stolen exam" --seconds 60
  python3 write_story.py --revise stories/2026-12-18/story.json --feedback "make the ending sadder"

Writes stories/<date>-<n>/story.json and prints its path. The file is checked with the kit's own rules;
if the model breaks one, the errors are sent back to it, up to three times.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemini as G      # noqa: E402
import pipeline as P    # noqa: E402

SHOT = {
    "type": "object",
    "properties": {
        "id": {"type": "integer"},
        "location": {"type": "string"},
        "type": {"type": "string", "enum": sorted(P.SHOT_TYPES)},
        "characters": {"type": "array", "items": {"type": "string"}},
        "seconds": {"type": "number"},
        "camera": {"type": "string"},
        "action": {"type": "string"},
        "speaker": {"type": "string"},
        "line": {"type": "string"},
    },
    "required": ["id", "location", "type", "characters", "seconds", "camera", "action"],
}
PERSON = {
    "type": "object",
    "properties": {k: {"type": "string"} for k in ("key", "name", "role", "look", "outfit", "voice")},
    "required": ["key", "name", "role", "look", "outfit", "voice"],
}
PLACE = {"type": "object", "properties": {k: {"type": "string"} for k in ("key", "name", "look")},
         "required": ["key", "name", "look"]}
SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"}, "hook": {"type": "string"}, "cliffhanger": {"type": "string"},
        "style": {"type": "string"},
        "characters": {"type": "array", "items": PERSON},
        "locations": {"type": "array", "items": PLACE},
        "shots": {"type": "array", "items": SHOT},
    },
    "required": ["title", "hook", "cliffhanger", "style", "characters", "locations", "shots"],
}

RULES = """You write one episode of a vertical AI-generated mini-drama for Instagram Reels, in Russian.
Format: a photorealistic short drama, about {seconds} seconds, 9:16, with a strong hook in the first 2 seconds
and a cliffhanger in the last shot. Every episode has its own new characters and story.

Hard rules (the video model needs them):
- 2 or 3 characters in total, never more. At most 2 characters may appear on screen in any shot.
- 1 or 2 locations. Keep consecutive shots in the same location where possible.
- {min_shots} to {max_shots} shots. Each shot 1.5 to 5 seconds. The sum of all shots is {seconds} seconds (+-5).
- Shot "type" is one of: {types}. An "insert" is a close detail (a hand, an object) and has no speaker.
- A shot has at most one speaker. The speaker must be in that shot's "characters".
- Lines are in Russian, 1 to 7 words, natural spoken language. About half the shots have a line.
- "action" and "camera" are in English, concrete and visual, one sentence each. No text, signs or screens to read.
- "look" describes face, age and hair precisely; "outfit" names clothes and colours; "voice" says male or female and the tone.
- Adults only (18+). No real people, no brands, no violence beyond a slap, no nudity.
- "key" is a short lowercase latin id (lena, artyom, library). Shot ids count 1, 2, 3...
- "style" is one line of visual style, photorealistic.
"""


def to_story(raw):
    """Model output (lists with keys) -> kit story format (dicts keyed by id)."""
    story = {k: raw[k] for k in ("title", "hook", "cliffhanger", "style")}
    story["characters"] = {c["key"]: {k: c[k] for k in ("name", "role", "look", "outfit", "voice")} for c in raw["characters"]}
    story["locations"] = {l["key"]: {"name": l["name"], "look": l["look"]} for l in raw["locations"]}
    shots = []
    for n, s in enumerate(raw["shots"], 1):
        shot = {k: s[k] for k in ("location", "type", "characters", "seconds", "camera", "action")}
        shot["id"] = n
        if s.get("speaker") and s.get("line"):
            shot["speaker"], shot["line"] = s["speaker"], s["line"]
        shots.append(shot)
    story["shots"] = shots
    story["episode"] = 1
    return story


def check(story, seconds):
    series = P.load(HERE / "series.json")
    ep = json.loads(json.dumps(story))
    merged = P.with_story_cast({**series, "characters": {}, "locations": {}}, ep)
    errs = list(P.validate(merged, ep))
    total = sum(s["seconds"] for s in story["shots"])
    if abs(total - seconds) > 8:
        errs.append(f"the shots add up to {total:g} s, the target is {seconds} s")
    if len(story["characters"]) > 3:
        errs.append(f"{len(story['characters'])} characters; use at most 3")
    for s in story["shots"]:
        if len(s["characters"]) > 2:
            errs.append(f"shot {s['id']} has {len(s['characters'])} characters on screen; at most 2")
        if s["seconds"] > 5 or s["seconds"] < 1:
            errs.append(f"shot {s['id']} is {s['seconds']} s; keep shots between 1.5 and 5 s")
        if s.get("line") and len(s["line"].split()) > 9:
            errs.append(f"shot {s['id']}: the line is too long for one shot")
    return errs


def write(theme=None, seconds=60, base=None, feedback=None, spend=None):
    n_shots = max(6, round(seconds / 2.6))
    prompt = RULES.format(seconds=seconds, min_shots=n_shots - 4, max_shots=n_shots + 4, types=", ".join(sorted(P.SHOT_TYPES)))
    if base:
        prompt += ("\nHere is the current episode as JSON. Rewrite it following the producer's note, keep what the note "
                   f"does not touch.\nProducer's note: {feedback}\nCurrent episode:\n{json.dumps(base, ensure_ascii=False)}\n")
    elif theme:
        prompt += f"\nTheme for this episode: {theme}\n"
    else:
        prompt += "\nChoose a fresh theme yourself: workplace, university, family, romance, a secret, a rivalry, a mistake.\n"
    errs = []
    for attempt in range(3):
        ask = prompt if not errs else prompt + "\nYour previous answer broke these rules, fix them:\n- " + "\n- ".join(errs)
        story = to_story(G.text_json(ask, SCHEMA, spend))
        errs = check(story, seconds)
        if not errs:
            return story
    raise G.GeminiError("the story still breaks the rules after 3 tries:\n- " + "\n- ".join(errs))


def save(story, out_dir=None):
    if out_dir is None:
        day = dt.date.today().isoformat()
        n = 1
        while (HERE / "stories" / f"{day}-{n}").exists():
            n += 1
        out_dir = HERE / "stories" / f"{day}-{n}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "story.json"
    path.write_text(json.dumps(story, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def summary(story):
    """The script as a person reads it (for Telegram)."""
    chars = story["characters"]
    out = [f"«{story['title']}»  ~{sum(s['seconds'] for s in story['shots']):g} с, {len(story['shots'])} кадров", "",
           "Герои: " + "; ".join(f"{c['name']} ({c['role']})" for c in chars.values()),
           "Место: " + "; ".join(l["name"] for l in story["locations"].values()), ""]
    for s in story["shots"]:
        line = f"\n   {chars[s['speaker']]['name']}: «{s['line']}»" if s.get("line") else ""
        out.append(f"{s['id']}. {s['action']}{line}")
    out += ["", f"Финал: {story['cliffhanger']}"]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theme")
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--revise")
    ap.add_argument("--feedback")
    ap.add_argument("--max-usd", type=float, default=1.0)
    a = ap.parse_args()
    spend = G.Spend(a.max_usd)
    if a.revise:
        base = P.load(a.revise)
        story = write(seconds=a.seconds, base=base, feedback=a.feedback or "improve it", spend=spend)
        path = save(story, Path(a.revise).parent)
    else:
        story = write(a.theme, a.seconds, spend=spend)
        path = save(story)
    print(summary(story))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
