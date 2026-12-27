# Meridian triage set

`meridian_triage.jsonl`: 1,200 synthetic customer messages for a fictional travel company, 8 routes, 150 per route.

**Provenance.** Written on 17 October 2026 by eight claude-haiku subagents (one per route) in a Claude Code session, from the route definitions in `raw/` prompts: 30 scenarios per route, 5 variants per scenario (five writer personas), scenarios 26 to 30 are boundary cases that mention a neighboring route. No seed (the generator has none); regenerating gives different text. Raw per-route files are in `raw/`.

**Checks run:** valid JSON, 150 lines and 30 scenarios per route, no duplicate texts, no message names its own route. **Not checked:** label correctness by a person. Every label is the generator's intended route. Treat the test split as unverified until a human has read it.

**Splits** are by scenario, so the five variants of one situation never straddle splits: per route 20 scenarios train, 5 calibration, 5 test (seed 20261030), giving 800, 200, 200 messages. Test items are 40 clusters of 5 variants, so the effective sample is smaller than 200; use clustered standard errors.

Messages are short (8 to 51 words), so they do not exercise a long-context encoder.

## Field and link labels (chapter 7, extraction)

`meridian_fields.jsonl`: 400 messages of `meridian_triage.jsonl` (all 200 test messages and 200 training messages drawn with seed 20261227), each with its spans as `[type, text]` pairs, text copied exactly from the message. Types: `BOOKING_REF`, `DATE` (a calendar day, date, weekday or month, including today, tomorrow and yesterday; not durations, periods or times of day), `CITY` (cities, towns, islands and island groups; not countries or landmarks; "Lisbon airport" gives the city only) and `AMOUNT` (money, with or without a currency). No message names an airport by its own name or code, so there is no airport type.

**Provenance.** Labeled on 27 December 2026 by eight Claude Sonnet subagents in a Claude Code session, 50 messages each, reading every message (no scripts or patterns). **Checks run:** every span occurs in its message; all 200 test messages were read in full by hand against the rules above, and a second, earlier labeling of the same 200 test messages (pattern-assisted, discarded) disagreed on one message, where the reading was right. **Not checked by hand:** the 200 training labels.

`meridian_links.jsonl`: 300 synthetic messages that each name two bookings with two different requests (for example a lost bag on one booking and a cancellation on the other), with the route of each booking reference. Written by one Claude Sonnet subagent on 27 December 2026, seven routes, references unique across the file; split at random (seed 7) into 200 train and 100 test messages. **Checks run:** valid JSON, both references occur verbatim, the two labels differ, unique ids and references; a sample of 8 read by hand.

`common_words.txt`: the 1,961 lowercase English words that are also place names in the GeoNames-derived gazetteer of Listing 7.13 (from `geonamescache` 3.0.2, MIT; GeoNames data CC BY 4.0, https://www.geonames.org). The words come from the public-domain Webster's Second International word list (`/usr/share/dict/web2`), shipped here so the listing runs on any system. A place name on this list matches only when it is capitalized and does not open a sentence.
