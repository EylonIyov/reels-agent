# Video Attraction Identifier

Give it a TikTok / Instagram Reel / Facebook Reel URL. It tells you which restaurant,
hotel, or attraction the video shows, and where to book it.

```bash
curl -X POST localhost:8000/v1/analyze \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://www.tiktok.com/@user/video/7300000000000000000"}'
```

```json
{
  "status": "ok",
  "attraction": { "name": "Bar Luce", "kind": "cafe", "city": "Milan", "confidence": 0.93 },
  "booking": { "url": "https://www.opentable.it/r/bar-luce", "kind": "reservation", "verified": true },
  "evidence": [{ "source": "caption", "excerpt": "coffee at Bar Luce" }],
  "meta": { "tier_reached": 1, "latency_ms": 3200, "cached": false }
}
```

## How it works

An OpenAI agent works through three tiers, **stopping as soon as it has a name**. Each
tier costs several times the one before, so the ordering is the whole design:

| Tier | Signal | Where the name hides | ~Cost | ~Added latency |
|------|--------|----------------------|-------|----------------|
| 1 | caption, hashtags, location tag | written by the poster | $0.002 | 2s |
| 2 | audio transcript | spoken in the voiceover | $0.01 | 8s |
| 3 | sampled frames → vision/OCR | storefront signs, text overlays | $0.02–0.05 | 10s |

Once it has a name, `resolve_place` grounds it against Google Places — turning a fuzzy
string from a video into a business that provably exists, with an official website — and
then `web_search` + `fetch_page` find and *verify* the booking link.

See [docs/DESIGN.md](docs/DESIGN.md) for the full rationale.

## Setup

Requires Python 3.11+ and **ffmpeg on PATH** (Tiers 2 and 3 need it).

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows;  source .venv/bin/activate on Unix
pip install -e ".[dev]"
cp .env.example .env            # then fill in your keys
uvicorn app.main:app --reload
```

`GET /health` reports whether ffmpeg and both API keys are actually wired up:

```json
{ "status": "ok", "yt_dlp": "2026.07.04", "ffmpeg": true,
  "openai_configured": true, "places_configured": true }
```

Interactive API docs at `http://localhost:8000/docs`.

### Keys

| Variable | Needed for |
|---|---|
| `OPENAI_API_KEY` | the agent, transcription, and vision |
| `GOOGLE_MAPS_API_KEY` | grounding names to real places (enable **Places API (New)**) |

### Instagram and Facebook need cookies

TikTok works unauthenticated. Instagram and Facebook generally do not — without cookies
you'll get a `422 post_unavailable`. Set one of:

```bash
YTDLP_COOKIES_FROM_BROWSER=firefox   # most reliable; Chrome encrypts its cookie store
YTDLP_COOKIES_FILE=/path/to/cookies.txt
```

## Responses

`200` with `status: "ok"` — identified.

`200` with `status: "not_identified"` — the video was readable but names no place. This is
a legitimate outcome, not an error, so clients don't have to catch an exception for the
common case of a reel showing an unnamed beach.

Errors are typed and carry a `code`:

| Status | Code | Meaning |
|---|---|---|
| 400 | `unsupported_url` | not a TikTok/Instagram/Facebook URL |
| 422 | `post_unavailable` | private, deleted, geo-blocked, or login-walled |
| 413 | `media_too_large` | over `MAX_DURATION_SECONDS` / `MAX_FILESIZE_MB` |
| 502 | `fetch_failed` | yt-dlp couldn't reach the post |
| 504 | `agent_timeout` | exceeded `AGENT_TIMEOUT_SECONDS` |

## Cost control

- **Tiering** — most requests never download the video at all.
- **Caching** — normalized URL keys, so the same reel shared by many users hits cache.
  Share-tracking params (`igsh`, `utm_*`, `fbclid`) are stripped before keying.
- **Guards** — `MAX_DURATION_SECONDS`, `MAX_FILESIZE_MB`, `MAX_FRAMES`, `MAX_AGENT_TURNS`.
- **`meta.tier_reached`** is measured from the tools that actually ran, not self-reported
  by the model. Watch its distribution — it's the leading indicator of spend.

## Tests

```bash
pytest              # unit + API tests, no network or keys required
pytest -m live      # hits real platforms and APIs
```

## Notes

- Downloaded video is written to a per-request temp dir and deleted in a `finally`,
  regardless of outcome. Nothing is retained.
- Check the platforms' terms of service before running this publicly.
