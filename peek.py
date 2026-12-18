#!/usr/bin/env python3
"""Cheap check before the heavy job: is there a new Telegram message, or is a daily script due?
Uses only the standard library and reads messages without marking them read. Prints work=true/false."""
import datetime as dt
import json
import os
import sys
import urllib.request
from pathlib import Path

st_path = Path(__file__).resolve().parent / "state" / "bot.json"
st = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else {"offset": 0, "waiting": None}
daily = "--daily" in sys.argv and not st.get("waiting") and st.get("last_daily") != dt.date.today().isoformat()
new = False
token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
if token:
    url = f"https://api.telegram.org/bot{token}/getUpdates?timeout=0&limit=1&offset={st.get('offset', 0) + 1 if st.get('offset') else 0}"
    with urllib.request.urlopen(url, timeout=30) as r:
        new = bool(json.load(r).get("result"))
work = daily or new
print(f"work={'true' if work else 'false'}")
out = os.environ.get("GITHUB_OUTPUT")
if out:
    with open(out, "a") as f:
        f.write(f"work={'true' if work else 'false'}\n")
