# AI Reels bot

Every morning it writes a new one-minute Russian drama episode (AI Reels) and sends the script to Telegram.
Reply **ok** and it makes the video with the Gemini API (character sheets, clips, a speech check that
regenerates wrong clips, captions on the real speech) and sends the finished 1080×1920 video back.
You watch it with sound and post it to Instagram yourself.

## Messages to the bot
| You send | It does |
| --- | --- |
| `ok` / `да` / `հա` | makes the video of the waiting script |
| `new` or `new: тема` | writes another script, optionally on that theme |
| any other text | rewrites the waiting script with your notes |
| `/status` | what is waiting, how many videos, money spent |

## Files
| File | Job |
| --- | --- |
| `write_story.py` | writes a story file with its own cast; checks it against the kit's rules |
| `produce.py` | sheets → clips → speech check → redo → assembly; stops before passing `MAX_USD` |
| `gemini.py` | the Gemini API calls; `python gemini.py probe` tests a key; `GEMINI_MOCK=1` tests without one |
| `bot.py`, `peek.py` | Telegram; `peek.py` is the 10-second check that decides whether the heavy job runs |
| `pipeline.py`, `speech_check.py`, `assemble.py` | the kit: shot grouping, prompts, speech check, assembly |
| `.github/workflows/bot.yml` | the schedule: script at 09:17 Dubai, Telegram checked every 15 minutes |
| `.github/workflows/probe.yml` | run by hand once to test the API key |

## Settings
Secrets: `GEMINI_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`.
Variables (optional): `MAX_USD` (cap per video, default 12), `EPISODE_SECONDS` (60), `VIDEO_RESOLUTION` (720p).
Put mp3 files in `music/` to lay a quiet track under each video.

## Cost
Video about $0.074 a second at 720p, images about $0.034 each, a script about $0.01.
A 60-second episode is about $5 for one pass and up to $12 with regenerated clips.
GitHub Actions is free for public repositories. In a private repository the free allowance is
2,000 minutes a month: change the 15-minute schedule in `bot.yml` to `0 * * * *` (hourly).

## Test without spending
```
GEMINI_MOCK=1 GEMINI_MOCK_TEXT=tests/mock_story_raw.json TELEGRAM_MOCK=/tmp/tg TELEGRAM_CHAT_ID=1 \
  EPISODE_SECONDS=15 python bot.py tick --daily
```
