#!/usr/bin/env python3
"""The Telegram side: send the day's script for approval, read the answer, make and send the video.

  python3 bot.py tick            read new messages and act on them (run every few minutes)
  python3 bot.py tick --daily    the same, and first propose today's story if none is waiting

Messages the bot understands (only from TELEGRAM_CHAT_ID):
  ok / да / հա / այո        make the video of the waiting script
  new  or  new: <theme>     write another script (optionally on that theme)
  anything else             taken as notes: the waiting script is rewritten with them
  /status                   what is waiting and what was spent

State lives in state/bot.json (committed back to the repo by the workflow), so each run knows
which script is waiting. Secrets come from the environment: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, GEMINI_API_KEY.
"""
import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemini as G          # noqa: E402
import write_story as W     # noqa: E402

STATE = HERE / "state" / "bot.json"
YES = {"ok", "ок", "okay", "да", "go", "yes", "հա", "այո", "ha", "ayo", "👍"}
MAX_TG_VIDEO = 49 * 1024 * 1024


# ---------- Telegram ----------

class Telegram:
    def __init__(self):
        self.token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        self.chat = str(os.environ.get("TELEGRAM_CHAT_ID", "")).strip()
        self.mock = os.environ.get("TELEGRAM_MOCK")          # a folder: messages are read from and written to files
        if not self.mock and not (self.token and self.chat):
            sys.exit("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be set")

    def _call(self, method, data=None, files=None, timeout=60):
        import requests
        r = requests.post(f"https://api.telegram.org/bot{self.token}/{method}", data=data, files=files, timeout=timeout)
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if not body.get("ok"):
            raise RuntimeError(f"Telegram {method}: {r.status_code} {str(body)[:300]}")
        return body["result"]

    def updates(self, offset):
        if self.mock:
            inbox = Path(self.mock) / "inbox.json"
            msgs = json.loads(inbox.read_text(encoding="utf-8")) if inbox.exists() else []
            inbox.write_text("[]", encoding="utf-8")
            return [{"update_id": offset + i, "message": {"chat": {"id": self.chat or "1"}, "text": t}}
                    for i, t in enumerate(msgs)]
        return self._call("getUpdates", {"offset": offset, "timeout": 0, "allowed_updates": json.dumps(["message"])})

    def send(self, text):
        for i in range(0, len(text), 3900):                  # Telegram's limit is 4,096 characters
            part = text[i:i + 3900]
            if self.mock:
                with open(Path(self.mock) / "outbox.txt", "a", encoding="utf-8") as f:
                    f.write(part + "\n-----\n")
            else:
                self._call("sendMessage", {"chat_id": self.chat, "text": part})

    def send_video(self, path, caption):
        path = Path(path)
        if path.stat().st_size > MAX_TG_VIDEO:              # bots may send at most 50 MB
            small = path.with_name(path.stem + "_tg.mp4")
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-c:v", "libx264", "-crf", "28",
                            "-preset", "veryfast", "-c:a", "aac", "-b:a", "128k", str(small)], check=True)
            path = small
        if self.mock:
            with open(Path(self.mock) / "outbox.txt", "a", encoding="utf-8") as f:
                f.write(f"[video {path.name}, {path.stat().st_size} bytes] {caption}\n-----\n")
            return
        with open(path, "rb") as f:
            self._call("sendVideo", {"chat_id": self.chat, "caption": caption[:1000], "supports_streaming": "true",
                                     "width": 1080, "height": 1920}, files={"video": f}, timeout=600)


# ---------- state ----------

def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"offset": 0, "waiting": None, "last_daily": None, "history": []}


def save_state(st):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")


def rel(p):
    return str(Path(p).resolve().relative_to(HERE))


# ---------- actions ----------

def propose(tg, st, theme=None):
    spend = G.Spend(float(os.environ.get("MAX_USD_STORY", 1)))
    story = W.write(theme, int(os.environ.get("EPISODE_SECONDS", 60)), spend=spend)
    path = W.save(story)
    st["waiting"] = {"story": rel(path), "since": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    tg.send("Новый сценарий. Ответь «ok», чтобы сделать видео, «new», чтобы получить другой, "
            "или напиши, что изменить.\n\n" + W.summary(story))


def revise(tg, st, notes):
    path = HERE / st["waiting"]["story"]
    spend = G.Spend(float(os.environ.get("MAX_USD_STORY", 1)))
    story = W.write(seconds=int(os.environ.get("EPISODE_SECONDS", 60)), base=json.loads(path.read_text(encoding="utf-8")),
                    feedback=notes, spend=spend)
    W.save(story, path.parent)
    tg.send("Исправил. «ok» — делаю видео.\n\n" + W.summary(story))


def produce(tg, st):
    story = HERE / st["waiting"]["story"]
    tg.send("Принято, делаю видео. Обычно это 15–40 минут.")
    r = subprocess.run([sys.executable, str(HERE / "produce.py"), str(story),
                        "--max-usd", os.environ.get("MAX_USD", "12")], capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-3000:], flush=True)
    report = json.loads((story.parent / "report.json").read_text(encoding="utf-8")) if (story.parent / "report.json").exists() else {}
    spent = report.get("spent_usd", "?")
    if report.get("status", "").startswith("done") and report.get("video"):
        note = ""
        if report.get("still_failing"):
            note = f"\nВнимание: клипы {report['still_failing']} не прошли проверку речи — посмотри их внимательно."
        if not report.get("speech_checked"):
            note += "\nПроверка речи не делалась (нет моделей)."
        tg.send_video(report["video"], f"Готово: {story.parent.name}. Потрачено ~${spent}.{note}\n"
                                       "Посмотри со звуком и выложи в Instagram.")
        st["history"].append({"story": st["waiting"]["story"], "spent_usd": spent, "status": report["status"],
                              "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
        st["waiting"] = None
    else:
        err = report.get("error") or (r.stderr.strip().splitlines() or ["unknown error"])[-1]
        tg.send(f"Видео не получилось: {err}\nПотрачено ~${spent}. Ответь «ok», чтобы продолжить с того же места.")


def handle(tg, st, text):
    t = text.strip()
    low = t.lower().strip(" .!")
    if low in ("/status", "status"):
        w = st["waiting"]["story"] if st["waiting"] else "ничего"
        spent = sum(float(h["spent_usd"]) for h in st["history"] if isinstance(h.get("spent_usd"), (int, float)))
        tg.send(f"Ждёт ответа: {w}\nВидео сделано: {len(st['history'])}, потрачено ~${spent:.2f}")
    elif low in ("/new", "new", "նոր") or re.match(r"^(/?new|նոր)\s*[:\-]", low):
        theme = t.split(":", 1)[1].strip() if ":" in t else None
        propose(tg, st, theme)
    elif low in YES or low.startswith("/ok"):
        if st["waiting"]:
            produce(tg, st)
        else:
            tg.send("Сейчас нет сценария. Напиши «new» или «new: тема».")
    elif st["waiting"]:
        revise(tg, st, t)
    else:
        propose(tg, st, t)                                  # no script waiting: treat the text as a theme


def tick(daily):
    tg = Telegram()
    st = load_state()
    if daily and not st["waiting"] and st.get("last_daily") != dt.date.today().isoformat():
        st["last_daily"] = dt.date.today().isoformat()
        try:
            propose(tg, st)
        except G.GeminiError as e:
            tg.send(f"Не смог написать сценарий: {e}")
        save_state(st)
    for u in tg.updates(st["offset"] + 1 if st["offset"] else 0):
        st["offset"] = max(st["offset"], u["update_id"])
        save_state(st)                                     # mark it read before acting: a crash will not repeat it
        msg = u.get("message") or {}
        if str(msg.get("chat", {}).get("id")) != str(tg.chat or "1") or not msg.get("text"):
            continue                                       # only the owner's chat, only text
        try:
            handle(tg, st, msg["text"])
        except G.GeminiError as e:
            tg.send(f"Ошибка: {e}")
        save_state(st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["tick"])
    ap.add_argument("--daily", action="store_true")
    a = ap.parse_args()
    tick(a.daily)


if __name__ == "__main__":
    main()
