#!/usr/bin/env python3
"""Small Gemini API client for this project: text (JSON), images (Nano Banana) and video (Omni Flash).

It talks to the Interactions API over plain HTTPS, so there is no SDK version to keep in step:
  POST https://generativelanguage.googleapis.com/v1beta/interactions
The API key is read from the GEMINI_API_KEY environment variable and is never written anywhere.

Mock mode (GEMINI_MOCK=1) makes no network calls and costs nothing. It returns a placeholder image,
a placeholder video of the asked length, and for text whatever file GEMINI_MOCK_TEXT points to.
If GEMINI_MOCK_CLIPS names a folder, a video request is answered with the next clip from that folder,
in name order, so the whole chain can be tested with real clips (for example ones made in Google Flow).

Run `python3 gemini.py probe` once with a real key: it makes one 3-second 360p video (about $0.08)
and one small image, and prints where in the answer the media was found. Use it when the API changes.
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

API = "https://generativelanguage.googleapis.com/v1beta"
MODELS = {
    "text": os.environ.get("GEMINI_TEXT_MODEL", "gemini-3.6-flash"),
    "image": os.environ.get("GEMINI_IMAGE_MODEL", "gemini-nano-banana-3"),
    "video": os.environ.get("GEMINI_VIDEO_MODEL", "gemini-omni-1.2-flash"),
}
# USD, Standard paid tier, read 18 Dec 2026. Video: per second of output. Image: per 1K image.
PRICES = {"video": {"360p": 0.025, "720p": 0.074, "1080p": 0.11}, "image": 0.034, "text_call": 0.01}


class GeminiError(RuntimeError):
    pass


class Spend:
    """Adds up the estimated cost of every call and refuses a call that would pass the cap."""

    def __init__(self, cap_usd):
        self.cap, self.total, self.items = float(cap_usd), 0.0, []

    def check(self, what, usd):
        if self.total + usd > self.cap + 1e-9:
            raise GeminiError(f"budget: {what} would cost about ${usd:.2f}; spent ${self.total:.2f} of the ${self.cap:.2f} cap")

    def add(self, what, usd):
        self.total += usd
        self.items.append((what, round(usd, 3)))


def mock_mode():
    return os.environ.get("GEMINI_MOCK") == "1"


# ---------- HTTP ----------

def _key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise GeminiError("GEMINI_API_KEY is not set")
    return key


def _post(body, timeout=600, tries=3):
    import requests
    last = None
    for attempt in range(tries):
        try:
            r = requests.post(f"{API}/interactions", json=body, timeout=timeout,
                              headers={"x-goog-api-key": _key(), "Content-Type": "application/json"})
        except requests.RequestException as e:          # network trouble: wait and try again
            last = f"network: {e}"
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r.json()
        last = f"HTTP {r.status_code}: {r.text[:600]}"
        if r.status_code in (429, 500, 502, 503, 504):  # busy or rate-limited: back off
            time.sleep(20 * (attempt + 1))
            continue
        break                                           # a 4xx is our request's fault: do not repeat it
    raise GeminiError(last or "no answer")


def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def _find_media(answer, kind):
    """The media item in an Interactions answer: steps[].content[] with type 'video' / 'image'.
    Older and newer answer shapes differ, so search the whole answer for the first fitting item."""
    for d in _walk(answer):
        if d.get("type") == kind and (d.get("data") or d.get("uri")):
            return d
    for d in _walk(answer):                             # some answers name it by mime type only
        if str(d.get("mime_type", "")).startswith(kind + "/") and (d.get("data") or d.get("uri")):
            return d
    return None


def _find_text(answer):
    parts = [d["text"] for d in _walk(answer) if d.get("type") == "text" and isinstance(d.get("text"), str)]
    if not parts and isinstance(answer.get("output_text"), str):
        parts = [answer["output_text"]]
    return parts[-1] if parts else None


def _fetch_uri(uri, dest):
    """Media delivered as a file: wait until the file is ACTIVE, then download it."""
    import requests
    headers = {"x-goog-api-key": _key()}
    name = uri.split("/v1beta/")[-1] if "/v1beta/" in uri else uri
    if not name.startswith("files/"):
        name = "files/" + name.split("files/")[-1]
    for _ in range(120):                                # up to 10 minutes
        r = requests.get(f"{API}/{name.split(':')[0]}", headers=headers, timeout=60)
        if r.status_code == 200:
            state = r.json().get("state", "ACTIVE")
            if state == "FAILED":
                raise GeminiError(f"file {name} failed on the server")
            if state == "ACTIVE":
                break
        time.sleep(5)
    for url in (f"{API}/{name.split(':')[0]}:download?alt=media", uri):
        r = requests.get(url, headers=headers, timeout=300)
        if r.status_code == 200 and len(r.content) > 1000:
            Path(dest).write_bytes(r.content)
            return
    raise GeminiError(f"could not download {uri}")


def _save_media(item, dest):
    if item.get("data"):
        Path(dest).write_bytes(base64.b64decode(item["data"]))
    else:
        _fetch_uri(item["uri"], dest)


def _image_part(path):
    p = Path(path)
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return {"type": "image", "mime_type": mime, "data": base64.b64encode(p.read_bytes()).decode()}


# ---------- the three calls ----------

def text_json(prompt, schema, spend=None):
    """One text call that must return JSON matching `schema`."""
    if mock_mode():
        src = os.environ.get("GEMINI_MOCK_TEXT")
        if not src:
            raise GeminiError("mock mode: set GEMINI_MOCK_TEXT to a JSON file to return")
        return json.loads(Path(src).read_text(encoding="utf-8"))
    if spend:
        spend.check("story text", PRICES["text_call"])
    answer = _post({"model": MODELS["text"], "input": prompt,
                    "response_format": {"type": "text", "mime_type": "application/json", "schema": schema}}, timeout=300)
    if spend:
        spend.add("story text", PRICES["text_call"])
    text = _find_text(answer)
    if not text:
        raise GeminiError("no text in the answer: " + json.dumps(answer)[:400])
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(text)


def image(prompt, dest, aspect="16:9", refs=(), spend=None):
    """One image (for example a character sheet) saved to `dest` as PNG."""
    if mock_mode():
        w, h = (1536, 864) if aspect == "16:9" else (864, 1536)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c=0x8a8f99:s={w}x{h}",
                        "-frames:v", "1", str(dest)], check=True)
        return dest
    if spend:
        spend.check("image", PRICES["image"])
    parts = [_image_part(r) for r in refs] + [{"type": "text", "text": prompt}]
    answer = _post({"model": MODELS["image"], "input": parts if refs else prompt,
                    "response_format": {"type": "image", "aspect_ratio": aspect, "image_size": "1K"}}, timeout=300)
    item = _find_media(answer, "image")
    if not item:
        raise GeminiError("no image in the answer: " + json.dumps(answer)[:400])
    _save_media(item, dest)
    if spend:
        spend.add("image", PRICES["image"])
    return dest


_mock_clips = None


def video(prompt, dest, seconds, refs=(), aspect="9:16", resolution="720p", spend=None):
    """One video clip with sound, `seconds` long (3 to 15), saved to `dest`."""
    seconds = int(min(15, max(3, round(seconds))))
    if mock_mode():
        global _mock_clips
        folder = os.environ.get("GEMINI_MOCK_CLIPS")
        if folder:
            if _mock_clips is None:
                _mock_clips = sorted(Path(folder).glob("*.mp4"))
            if not _mock_clips:
                raise GeminiError("mock mode: no clips left in GEMINI_MOCK_CLIPS")
            Path(dest).write_bytes(_mock_clips.pop(0).read_bytes())
        else:
            w, h = (720, 1280) if aspect == "9:16" else (1280, 720)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r=24:d={seconds}",
                            "-f", "lavfi", "-i", f"anoisesrc=a=0.01:d={seconds}", "-shortest",
                            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(dest)], check=True)
        if spend:
            spend.add(f"video {seconds}s (mock)", 0.0)
        return dest
    usd = seconds * PRICES["video"].get(resolution, PRICES["video"]["720p"])
    if spend:
        spend.check(f"video {seconds}s", usd)
    parts = [_image_part(r) for r in refs] + [{"type": "text", "text": prompt}]
    body = {"model": MODELS["video"], "input": parts if refs else prompt,
            "response_format": {"type": "video", "duration": f"{seconds}s", "aspect_ratio": aspect,
                                "resolution": resolution, "delivery": "uri"}}
    answer = _post(body, timeout=900, tries=2)
    item = _find_media(answer, "video")
    if not item and answer.get("id"):                   # the create answer may come before the media: ask again
        import requests
        for _ in range(60):
            time.sleep(10)
            r = requests.get(f"{API}/interactions/{answer['id']}", headers={"x-goog-api-key": _key()}, timeout=120)
            if r.status_code == 200:
                item = _find_media(r.json(), "video")
                if item:
                    break
    if not item:
        raise GeminiError("no video in the answer: " + json.dumps(answer)[:600])
    _save_media(item, dest)
    if spend:                                           # charged as soon as a video came back
        spend.add(f"video {seconds}s {resolution}", usd)
    return dest


def probe():
    """One tiny real call of each kind, to confirm the request and answer shapes."""
    out = Path(tempfile.mkdtemp())
    print("models:", MODELS)
    img = image("A plain red apple on a white table, photo.", out / "probe.png")
    print("image ok:", img, Path(img).stat().st_size, "bytes")
    vid = video("A red apple rolls slowly across a white table. Quiet room. No speech.", out / "probe.mp4", 3,
                resolution="360p")
    print("video ok:", vid, Path(vid).stat().st_size, "bytes")
    data = text_json("Return a JSON object with one key 'ok' set to true.",
                     {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]})
    print("text ok:", data)


if __name__ == "__main__":
    if sys.argv[1:] == ["probe"]:
        probe()
    else:
        print(__doc__)
