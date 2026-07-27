# Design Doc — Video Attraction Identifier Service

## Context

Short-form travel/food content (TikTok, Instagram Reels, Facebook Reels) is how people
discover places, but the discovery dead-ends: a viewer sees a great restaurant or hotel
in a reel and has no path from "I want to go there" to an actual booking. The name is
often only in the caption, spoken in the voiceover, or printed on a storefront sign in
one frame.

We are building a service that closes that gap. Given a single reel URL, it returns the
identified attraction and a link to book it, as JSON.

**Deliverable:** a Python service with an LLM agent (OpenAI SDK) that owns the
identification reasoning, a set of tools that give it access to the video and the web,
and a FastAPI endpoint wrapping it.

This is a greenfield project — `C:\Users\user\dev\video-identifying-agent` is currently
empty. Nothing to reuse; every file below is new.

**Decisions already locked in (from planning):**
- Tiered analysis: cheap metadata first, then audio transcription, and only then the
  expensive frame/OCR vision pass — each tier fires only if the previous one failed.
- Booking links grounded via Google Places, then web search for the reservation page.
- Synchronous endpoint for now, structured so an async job queue drops in later.

---

## 1. High-level flow

```
POST /v1/analyze { "url": "..." }
        │
        ▼
  normalize + cache lookup ──── hit ──► return cached
        │ miss
        ▼
  [deterministic] fetch_post_metadata   ← always runs, ~1s, free
        │
        ▼
  ┌─────────────────────────────────────────────┐
  │  AGENT LOOP (OpenAI Agents SDK)             │
  │                                             │
  │  Tier 1: reason over caption/hashtags/      │
  │          author/location tag                │
  │     └─ confident? ──► resolve               │
  │                 ▼ no                        │
  │  Tier 2: download_video → transcribe_audio  │
  │          (spoken name / voiceover)          │
  │     └─ confident? ──► resolve               │
  │                 ▼ no                        │
  │  Tier 3: read_video_frames                  │
  │          (on-screen text, signage, OCR)     │
  │                                             │
  │  Resolve:  resolve_place  (Google Places)   │
  │  Booking:  web_search → fetch_page (verify) │
  └─────────────────────────────────────────────┘
        │
        ▼
  structured output (Pydantic) → cache → JSON response
```

The metadata fetch is **deterministic and pre-agent**: it is needed in 100% of cases, so
running it before the loop saves a full model round-trip. The agent receives the metadata
in its first user message and decides from there whether Tier 2 is warranted.

---

## 2. Why tiered — and why transcription before OCR

The three tiers are ordered by cost, cheapest first, and each is a genuinely different
place the name can hide:

| Tier | Signal | Where the name lives | Rough cost | Rough added latency |
|---|---|---|---|---|
| 1 | caption, hashtags, location tag, author | written by the poster | ~$0.002 | ~2s |
| 2 | audio transcript | spoken in the voiceover | ~$0.01 | ~8s (incl. download) |
| 3 | sampled frames → vision | storefront sign, text overlay, menu | ~$0.02–0.05 | ~10s |

**Tier 2 (transcription) runs before Tier 3 (frames/OCR)** because it is several times
cheaper and lower-latency: one short audio file versus six full-resolution images through
a vision model. Creators in this genre narrate constantly — "we found this place called
Bar Luce" — so the voiceover carries the name often enough that reaching Tier 3 should be
the exception, not the norm. The video download is shared between the two tiers, so
escalating from 2 to 3 costs only the vision call, never a re-download.

Escalating only when needed keeps the median request cheap and fast while preserving the
tail accuracy that makes the product feel magic. The agent decides, but the decision is
constrained by explicit instructions and a confidence threshold (§6).

Tier 3 also stays reachable directly for the case where Tier 2 is impossible — a silent
video, or music-only audio with no speech. The agent should skip straight past a useless
transcript rather than treating an empty one as a reason to give up.

---

## 3. Tools

Seven tools. Each is a `@function_tool`-decorated async Python function with a Pydantic
return type, so the SDK generates the schema automatically.

### Tier 1 — metadata

**`fetch_post_metadata(url) -> PostMetadata`**
Wraps `yt_dlp.YoutubeDL(...).extract_info(url, download=False)`.
Returns: `caption/description`, `title`, `uploader` + `uploader_url`, `hashtags` (parsed
out of the caption), `location` (when the platform exposes a tagged place), `duration`,
`thumbnail_url`, `like/view counts`, `track/music title`.
Notes: TikTok works unauthenticated; **Instagram and Facebook increasingly require
cookies** — support `--cookies-from-browser firefox` / a `COOKIES_FILE` env var. Blocked
or login-walled posts must surface as a typed error, not a crash.

### Shared media prerequisite

**`download_video(url) -> DownloadedVideo`**
yt-dlp download to a per-request temp dir. Hard guards: `MAX_DURATION_SECONDS` (default
180), `MAX_FILESIZE_MB` (default 100), format capped at 720p. Returns local path,
duration, and `has_audio_stream`. Temp dir cleaned in a `finally` on the request.
Called once and memoized per request — Tier 3 reuses whatever Tier 2 downloaded.

### Tier 2 — audio

**`transcribe_audio(video_path) -> Transcript`**
`ffmpeg` extracts a mono 16kHz audio track, then OpenAI's transcription endpoint.
Returns text, detected language, and `is_speech` (false for music-only or silent audio).
Returns immediately with `is_speech: false` when the container has no audio stream, so
the agent gets a cheap, unambiguous signal to escalate to Tier 3 rather than burning a
turn on an empty string.

### Tier 3 — frames / OCR

**`read_video_frames(video_path, num_frames=6) -> FrameReadings`**
`ffmpeg` samples frames — prefer scene-change detection (`select='gt(scene,0.3)'`) with
an even-interval fallback — downscales to ~768px, base64-encodes, and sends them in one
multimodal call. The prompt asks specifically for: **on-screen text overlays, storefront
signage, menus, logos, receipts, street signs, and recognizable landmarks** — i.e. OCR
plus scene recognition, returned as structured candidate strings rather than prose.
This is the single most expensive tool; `num_frames` is capped by `MAX_FRAMES`.

### Resolution + booking

**`resolve_place(name, location_hint=None, kind_hint=None) -> ResolvedPlace | None`**
Google Places API — Text Search to find the candidate, then Place Details for the
canonical record. Returns `place_id`, canonical `name`, formatted address, city/country,
lat/lng, `website`, `types`, `rating`, `price_level`, `business_status`.
This is the grounding step: it turns a fuzzy string from a video into a real business
that provably exists, and hands us the official website for free.

**`web_search(query) -> list[SearchResult]`**
Finds the reservation/ticketing page. Two viable backends — pick one at implementation:
the SDK's hosted `WebSearchTool`, or an API like Tavily/Brave/SerpAPI behind our own
`@function_tool`. Recommend starting with the hosted tool (zero extra infra) and keeping
the wrapper thin so swapping is a one-file change.

**`fetch_page(url) -> PageSummary`**
Fetches a candidate booking URL and extracts text, so the agent can **verify** the page
actually offers booking rather than trusting a search snippet. Guards: 10s timeout, 2MB
cap, HTML only, no redirects to non-http(s) schemes.

### Booking-source priority

Encoded in the agent instructions, not hardcoded logic:
1. Official site reservation path (from Places `website` — e.g. `/reservations`, `/book`)
2. Category-appropriate OTA:
   - restaurant → OpenTable, Resy, TheFork, SevenRooms
   - hotel → Booking.com, official site, Expedia
   - tour/attraction/museum → GetYourGuide, Viator, Tiqets, official ticketing
3. If nothing bookable exists (e.g. a free public viewpoint, a walk-in-only stall),
   return `kind: "none"` with the official site or Maps URL as a fallback link.
   **Returning "not bookable" honestly is a success, not a failure.**

---

## 4. Output schema

Enforced via the SDK's `output_type=AnalysisResult` (Pydantic), so the model cannot
return malformed JSON.

```json
{
  "status": "ok",
  "input_url": "https://www.instagram.com/reel/ABC123/",
  "attraction": {
    "name": "Bar Luce",
    "kind": "restaurant",
    "address": "Largo Isarco 2, 20139 Milano MI, Italy",
    "city": "Milan",
    "country": "IT",
    "coordinates": { "lat": 45.4452, "lng": 9.2043 },
    "place_id": "ChIJ...",
    "website": "https://barluce.it",
    "confidence": 0.93
  },
  "booking": {
    "url": "https://www.opentable.it/r/bar-luce-milano",
    "provider": "opentable",
    "kind": "reservation",
    "verified": true
  },
  "evidence": [
    { "source": "caption",    "excerpt": "the prettiest cafe in Milan 🇮🇹 #milantravel" },
    { "source": "transcript", "excerpt": "(music only — no speech detected)" },
    { "source": "frame_ocr",  "excerpt": "BAR LUCE — signage above entrance, frame @ 4.2s" }
  ],
  "meta": {
    "tier_reached": 3,
    "tools_used": ["fetch_post_metadata", "download_video", "transcribe_audio",
                   "read_video_frames", "resolve_place", "web_search", "fetch_page"],
    "latency_ms": 21400,
    "estimated_cost_usd": 0.048
  }
}
```

The example above is deliberately the **worst case** — a generic caption and a music-only
soundtrack, forcing all three tiers. The common case stops at Tier 1 for ~$0.002 and ~3s.

`status` ∈ `ok` | `not_identified` | `unsupported_url` | `fetch_failed`.
`meta.tier_reached` ∈ `1` (metadata) | `2` (transcript) | `3` (frames/OCR) — this is the
single most useful field for cost monitoring, since tier distribution drives spend.

**`not_identified` returns HTTP 200**, with `attraction: null` and a `reason`. A reel of
an unnamed beach is a legitimate outcome, not a server error — clients shouldn't have to
catch an exception to handle it. Genuine failures (bad URL, login wall, platform block)
return 4xx with a typed error body.

`evidence` exists so a human can audit *why* the agent said what it said. It is also the
foundation of the eval set (§9) — without it, debugging a wrong answer means re-running
the whole pipeline blind.

---

## 5. Project structure

```
video-identifying-agent/
├── pyproject.toml
├── .env.example
├── README.md
├── docs/DESIGN.md               ← this document
├── app/
│   ├── main.py                  # FastAPI app, lifespan, exception handlers
│   ├── config.py                # pydantic-settings: keys, limits, model IDs
│   ├── models.py                # AnalysisResult, Attraction, Booking, Evidence
│   ├── errors.py                # typed exceptions → HTTP mapping
│   ├── api/
│   │   ├── routes.py            # POST /v1/analyze, GET /health
│   │   └── schemas.py           # AnalyzeRequest / AnalyzeResponse
│   ├── agent/
│   │   ├── runner.py            # build Agent, Runner.run(), max_turns, timeout
│   │   ├── prompts.py           # system instructions, escalation policy
│   │   └── tools/
│   │       ├── social.py        # fetch_post_metadata
│   │       ├── media.py         # download_video, transcribe_audio, read_video_frames
│   │       ├── places.py        # resolve_place
│   │       └── web.py           # web_search, fetch_page
│   ├── services/
│   │   ├── ytdlp.py             # yt-dlp wrapper, cookie handling, error mapping
│   │   ├── ffmpeg.py            # audio extract, frame sampling
│   │   ├── analyze.py           # analyze_video(url) — the async-ready seam
│   │   └── cache.py             # CacheBackend protocol + in-memory impl
└── tests/
    ├── fixtures/                # recorded yt-dlp info JSON, sample frames
    ├── test_tools.py
    ├── test_api.py
    └── evals/golden_set.jsonl
```

**Dependencies:** `openai-agents`, `openai`, `fastapi`, `uvicorn`, `pydantic`,
`pydantic-settings`, `yt-dlp`, `httpx`, `googlemaps` (or raw httpx to Places),
`selectolax`/`beautifulsoup4`, `pytest`, `pytest-asyncio`, `respx`.
**System deps:** `ffmpeg` on PATH.

---

## 6. Agent configuration

- **Model:** configurable via `config.py`, defaulting to a current GPT-5.x tier. A cheaper
  tier is enough for Tier 1 caption reasoning; the vision call may want a stronger tier.
  *Verify exact model IDs against `GET /v1/models` at implementation time rather than
  trusting anything hardcoded here — OpenAI's naming moves fast.*
- **`output_type=AnalysisResult`** for guaranteed-shape JSON.
- **`max_turns`** capped (~12) so a confused agent can't loop up tool spend.
- **Overall `asyncio.timeout`** (~90s) around the whole run.

**Escalation policy** lives in the system prompt and is explicit and strictly ordered:
> Work through the tiers in order and stop as soon as you have a specific business name.
>
> **Tier 1** — If the caption, hashtags, or location tag name a specific business, resolve
> it directly and stop. If they only describe it generically ("this hidden gem in Rome"),
> continue.
> **Tier 2** — Call `download_video`, then `transcribe_audio`, and look for a spoken name.
> If the transcript yields a specific business, stop here. Do **not** call
> `read_video_frames` while a usable transcript still explains the video.
> **Tier 3** — Only if the transcript is absent, speechless (`is_speech: false`), or names
> no specific place, call `read_video_frames` for signage and on-screen text.
>
> Never guess a name that appears in no evidence. Report confidence honestly; below 0.6,
> prefer `not_identified` over a wrong answer.

The "do not call `read_video_frames` while a usable transcript still explains the video"
line is the load-bearing one — without an explicit prohibition, agents tend to call every
available tool for reassurance, which silently makes every request a Tier 3 request. The
eval's tier-distribution metric (§9) is how we catch that regression.

That last line matters: a confidently wrong booking link is worse for the user than an
honest "couldn't identify it."

**Blocking calls:** yt-dlp and ffmpeg are synchronous and CPU/IO-heavy. Every call goes
through `anyio.to_thread.run_sync` so they never block the event loop.

---

## 7. API layer

```
POST /v1/analyze     { "url": "...", "force_refresh": false }  → AnalysisResult
GET  /health         → { "status": "ok", "ffmpeg": true, "yt_dlp": "2026.xx.xx" }
```

The async-ready seam is `services/analyze.py::analyze_video(url) -> AnalysisResult` — a
plain async function with no FastAPI types in its signature. The route today just awaits
it. Moving to jobs later means adding a `JobStore` and a worker that calls the *same*
function; the agent and tools are untouched.

Also included: request-ID middleware, structured JSON logging, per-IP rate limiting
(`slowapi`), and CORS.

**Caching** keyed on the normalized URL (strip tracking params, canonicalize the
platform's ID). TTL ~7 days. In-memory `dict` for the MVP behind a `CacheBackend`
protocol so Redis is a drop-in. This matters more than it looks: reels go viral, so
repeat URLs are common, and a cache hit turns a $0.03/15s request into a free instant one.

---

## 8. Constraints & risks

| Risk | Mitigation |
|---|---|
| IG/FB require login; yt-dlp gets blocked | Cookie file support; typed `fetch_failed` error; document the limitation |
| yt-dlp breaks when platforms change | Pin a version, but keep it easy to bump; extractor failures are expected maintenance |
| Wrong-city match (same restaurant name in 12 cities) | Pass a location hint from hashtags/location tag/spoken cues into `resolve_place`; verify city against evidence |
| Hallucinated booking URLs | `fetch_page` verification before setting `verified: true`; never emit an unverified URL without the flag |
| Cost blowout on long videos | Duration/filesize/frame caps, `max_turns`, cache |
| Platform ToS around downloading | Download only what's needed, hold it transiently, delete after the request. Flag for the user: **this is worth a legal read before any public launch.** |

---

## 9. Verification

**Unit** — mock yt-dlp/Places/OpenAI with recorded fixtures; assert each tool's error
mapping (private post, deleted video, no audio stream, oversized file).

**Integration** — `pytest` against a live-ish run with 3–5 real URLs, marked
`@pytest.mark.live` and excluded from CI.

**Eval set** — `tests/evals/golden_set.jsonl`: ~20–30 real reels with hand-labeled
expected attraction name + a known-good booking domain, spanning the hard cases
(caption-only, sign-only, spoken-only, non-English, no-name-anywhere). A
`scripts/run_eval.py` reports name-match rate, booking-link validity, tier distribution,
mean cost, and mean latency. This is the thing that tells us whether prompt changes
actually help, and it should exist before we start tuning prompts.

**Manual end-to-end**
```bash
uvicorn app.main:app --reload
curl -X POST localhost:8000/v1/analyze \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://www.tiktok.com/@user/video/123"}'
```
Confirm all three tiers with three hand-picked URLs:
- a reel naming the place in the caption → `tier_reached: 1`, under ~5s
- a generic-caption reel with a narrated name → `tier_reached: 2`, and
  `read_video_frames` **absent** from `tools_used`
- a generic-caption, music-only reel with the name on a sign → `tier_reached: 3`

Then open the returned booking URL and confirm it lands on a real reservation page.

---

## 10. Build order

1. Scaffold: `pyproject.toml`, `config.py`, `models.py`, `.env.example`
2. `services/ytdlp.py` + `fetch_post_metadata` — verify against real URLs from all 3 platforms
3. `resolve_place` + Places wiring
4. Minimal agent: Tier 1 only (metadata → resolve) with structured output
5. FastAPI route + `analyze_video` seam → **first working end-to-end vertical slice**
6. `services/ffmpeg.py` + `download_video` + `transcribe_audio` → **Tier 2**; confirm a
   generic-caption reel now escalates and resolves off the voiceover alone
7. `read_video_frames` → **Tier 3**; confirm it fires *only* on silent/uninformative
   transcripts, not on every media request
8. `web_search` + `fetch_page` + booking verification
9. Cache, rate limiting, structured logging
10. Golden set + eval script, then prompt tuning against it

Step 5 is the milestone worth optimizing for — a thin but complete path from URL to JSON,
before the expensive media tier gets built.

---

## Open questions for later

- Google Places billing is per-request and not trivial at volume — worth checking the
  pricing tier before scaling.
- Do we want affiliate/monetized booking links (Booking.com, GetYourGuide partner IDs)?
  That changes the booking-source priority and requires partner accounts.
- Multiple attractions in one reel (a "top 5 cafes in Lisbon" video) — current schema
  returns one. Extending to a list later is a schema change; worth deciding now if it's
  likely.
