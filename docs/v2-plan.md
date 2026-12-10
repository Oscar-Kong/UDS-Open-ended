# UDS Chatbot v2 — approved plan

This is the plan approved for the `v2` branch. Read it at the start of every
session. Work one step at a time, in the order below; after each step run both
test commands, update README and NOTES, commit, and push to `origin v2`.

## Locked decisions

- **Commit author:** `Saloni Shahi <278835095+SaloniShahi336@users.noreply.github.com>`, for this repo only.
- **Non-repetitive (Phase 1):** within one answer only — do not restate figures shown in the side panel or chart, and do not repeat sentences. Not across turns.
- **Embeddings (4c):** build the `local` option only. Off by default. No `endpoint` option (never send comment text to an outside host for embeddings).
- **Lato font:** kept (loaded from Google Fonts). It is a font, not a library.
- **Design source of truth:** follow `NOTES.md`, not `design-system/uds-chat/MASTER.md` (no shadows, no animation library).
- **Port:** 8788.

## Order

1a → 1b → **1c → 1d → UI-1 → UI-2 → UI-3 → UI-4 → UI-5** → **2a** → 2b → 2c → 3a → 3b → 4a → 4b → 4c → 5a → 5b → 5c → 5d → 5e → 5f.

(The UI steps and 1c/1d were inserted after 1a/1b during testing with Gemini Flash + Ollama gemma3:4b, Dash unavailable.)

In Phases 2 and 4, read reasons and groups through small helper functions, so moving them into the dataset profile in 5a is cheap.

## Status — completed (committed and pushed to origin/v2)

- **Setup** — `6e687fa` project rules (CLAUDE.md) + port 8788.
- **Phase 1** — shorter, non-repetitive answers; typo tolerance; plain language:
  - `20fc4e9` refuse plainly, numbers as digits, plain words (1a + 1a-fix).
  - `ad2ebd4` read misspelled question words, show how they were read (1b typo tolerance).
  - `d498201` keep summaries to two or three sentences that do not repeat on-screen counts (1a brevity).
  - `b3c1b3c` make the no-key / LLM-failed fallback summary two or three sentences (1c).
  - `00720de` explain why a model call failed; support Gemini and Ollama (1d).
- **UI batch:**
  - `e4ed0ae` narrow the left sidebar to 212px (UI-1).
  - `c82af95` UDS brand header in the sidebar (UI-2).
  - `b8d77f9` + `f4eee40` stance as a Northeastern-colored donut (UI-3).
  - `617b8fe` collapsible sidebar, choice saved in localStorage (UI-4).
  - `46be3d4` saved LLM connections in Library (UI-5).

### 1a-fix refinements already applied (from gemma testing)

- Numbers always as digits; checker flags a spelled-out number above ten; the writer retries once, then falls back to the headline.
- Explicit "can't answer" refusals for quantities the survey never measured (salary / pay, hiring / employment, GPA, score), refusal in the first sentence, no chart.
- Plain professional language: banned statistics jargon and opinion words, a Language check that warns (never fails).
- No-key comparison headline is a one-sentence plain gap.

## Remaining plan

### Phase 2: breakdown mode and charts that fit the question

**2a, breakdown counts** (`answer.py`, `planner.py`):
- "By college / by year / across levels / by campus" becomes a new `breakdown` mode. Today these are refused as "needs two groups".
- Each group gets: number of comments, explanations, yes %, leading reason, and the share for the reason asked about (if any).
- Groups with fewer than 20 comments are shown as "too few" and not ranked. At most 10 rows.
- Campus gets a caveat that campus data is unreliable before 2023, as NOTES records.
- The planner gets a `breakdown_by` field.

**2b, packet and checks** (`chat.py`): a new "Breakdown" block of counted lines, so every figure the LLM might use is in the packet. A `SYSTEM` rule for breakdowns: name the highest and lowest group, and the gap.

**2c, charts that fit the question** (`chat._dashboard`, `web/app.js`, `styles.css`):
- A clear rule maps the question type to a chart: yes/no → stance bars (donut); reasons → reason bars; two groups → table plus paired bars; breakdown by college/level/campus → one bar per group; breakdown by year → a small hand-drawn SVG line chart (no library).
- Charts use only numbers from the packet.

**Tests:** breakdown cases for each of the four groupings, a case where groups fall below 20, and checks that each question type gets the expected chart.

**Risks:**
- Breakdown questions produce bigger packets, so lines are capped.
- The SVG chart has to keep the brand look and work with keyboard and screen readers.
- "Graduates of 2024" must not trigger a breakdown by level.

### Phase 3: edit the last question

**3a** (`history.py`, `app.py`): `/api/chat` accepts `replace_last: true`. The server removes the last user and assistant messages and saves the new pair in one locked step. Only the last turn can be edited. The title is kept unless it was just the original question text.

**3b** (`web/app.js`, `styles.css`):
- An Edit button (SVG pencil icon) on the last user message only, and only when no answer is pending.
- Editing happens inline: Enter resends, Escape cancels.
- The old answer is replaced, not appended.

**Tests:** a history test that replaces the last turn: message count stays the same, other chats are untouched, and editing a chat that doesn't exist is rejected.

**Risk:** two tabs editing the same chat at once. The last write wins under the lock, which is acceptable.

### Phase 4: grounding layer to reduce made-up claims

**4a, better quote retrieval, standard library only** (new `pipeline/retrieve.py`, `answer._quotes`):
- Score explanations inside the slice by how well they match the question (BM25, a standard search-ranking formula). Then pick quotes that aren't near-copies of each other.
- Quotes stay explanations and stay inside the slice. Counts don't change.

**4b, stronger summary checker** (`check_accuracy.py`):
- Allowed numbers come only from the counted lines, note, scope and labels. Today any quote id, year or word count also counts as "allowed", which is too lenient.
- Single-digit numbers are checked too. A percent must appear as a percent in the packet, and a count as a count.
- Any reason or group the summary names must be in the packet.
- "Most" or "leading" must match the leading reason.
- In comparisons, words like "higher" or "more" must point the right way according to the Compare lines.
- Each quote must belong to the slice, not just exist somewhere in the file.

**4c, optional embeddings, off by default** (new `pipeline/embeddings.py`, `app.py` setting `EMBEDDINGS=off|local`):
- `local` only (no `endpoint` option — never send comment text to an outside host for embeddings).
- Embeddings only re-rank the quote candidates from 4a. They never touch counts.
- Vectors are cached under `data/`.
- With the setting off, or a missing package, or a failed call, the app falls back to 4a.

**Tests:**
- Retrieval: fixed questions return the expected quote ids, and all are explanations inside the slice.
- Checker: pasted summaries that should fail (wrong group, wrong direction, a quote id passed off as a figure) and good summaries that must keep passing.

**Risk:** a stricter checker can fail good LLM text. Run it against the current summaries, and new rules start as warnings until they've been tested.

### Phase 5: any future UDS open-ended dataset

**5a, dataset profile, no change in behaviour** (new `profiles/uds_advantage.json`, plus `answer.py`, `planner.py`, `chat.py`, `corpus.py`, `hard_filter.py`):
- Move everything currently hard-coded into a profile file: the survey question, column names, colleges/campuses/levels with their aliases and short names, year range, reasons and review notes, refusal text, sample questions, and `allow_sensitive_fields: false`.
- Safety net: before refactoring, save every test question's packet to a scratch file. After, the packets must match exactly.

**5b, upload CSV/XLSX** (`app.py`, new `pipeline/xlsx.py`):
- Excel is read with the standard library (`zipfile` + `xml.etree`).
- Uploads go to `data/uploads/<id>/`, with size limits.
- `.gitignore` gets a plain `data/` line. Today it lists individual files, so an upload file with a new name would not be ignored.

**5c, column mapping** (`web/*`, `app.py`):
- After upload, show each column with sample values and a best guess at what it is. Confirm the comment column, id, year and group columns.
- Columns whose names look like race, gender, ethnicity or sex are never loaded into the app's records unless the profile explicitly allows them.

**5d, question type:** yes/no + explain (uses the stance rules), open "what" (no stance), rating + explain. The short-reason word list comes from the profile.

**5e, theme builder with human approval:**
- Code proposes candidate themes from distinctive words and phrases in the explanations, each with counts and sample quotes.
- The person renames, edits the keyword patterns, merges, or rejects. Only approved themes are counted.
- Until then, the dataset answers scope and stance only.
- Optional: the LLM suggests a theme name from at most about 8 sample quotes, behind a setting and still needing approval.

**5f:** starter questions, placeholder text, Library text, planner prompt and evaluation cases all come from the active profile. The six UDS evaluation questions run only on the UDS profile.

**Tests:** profile loading and validation; the Excel reader on a small Excel file built inside the test itself (no file committed); detection of sensitive columns; applying a theme approval; one end-to-end question on a small synthetic dataset built in the test.

**Risks:**
- 5a is the biggest refactor, hence the snapshot comparison.
- Excel edge cases (dates, inline strings, merged cells).
- Detecting sensitive columns by name is imperfect, so it needs an explicit confirmation.
- Big uploads will be slow to load.
- Rules specific to UDS (campus before 2023, "law" handling) must stay in the UDS profile only.

## Cross-cutting rules (every phase)

- One change per commit; each phase is split into small commits (1a, 1b, …).
- Both test commands run on every change. Tests for non-packet features (history editing, the Excel reader, profiles) are functions that `check_accuracy.py` calls, so the two commands cover everything.
- The six evaluation questions stay unchanged; new cases go in separate lists.
- README and NOTES are updated in the same commit as each feature.
- Race and gender stay out of the interface unless a future dataset profile explicitly allows them.
