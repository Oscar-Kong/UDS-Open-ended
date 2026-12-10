# UDS open-ended prototype

A local viewer for one Northeastern graduate survey item:

> Do you feel Northeastern students have any advantages over non-Northeastern peers? Please explain.

The proposal asks for a chatbot that answers from these comments, shows quotations, and says when the evidence is not enough. This app is that chat, plus a library tab for the CSV and an evaluation tab for model scores. Answers use the hard-filtered comments. Without an LLM key, every answer is the filtered counts and quotations. With a key, the model writes only the short summary. The current endpoint is Dash at `https://api-llm.dashlab.studio/v1`, model `gemma4:31b`. When the key is accepted and a booking is active, the chat box lists the live model names from `GET /models` on that host. If the booking is inactive, the menu keeps the last names saved on this machine and says they are not available now. A key saved in Library overrides `.env`.

## Setup

You need Python 3.10 or newer. There is no `pip install`. The app uses the Python standard library, and the survey file `UDS_Cleaned.csv` is already in the repo. Race and gender are not in the chat.

Clone the repo and start the server from the project folder:

```bash
git clone https://github.com/Oscar-Kong/UDS-Open-ending.git
cd UDS-Open-ending
python3 app.py
```

Open http://127.0.0.1:8787. Leave that terminal running. Stop the server with Ctrl-C.

The first screen works with no key. To let a model write the summary, create a file named `.env` in the project folder (it stays on your machine and is not committed):

```
LLM_API_KEY=paste-the-key-here
LLM_BASE_URL=https://api-llm.dashlab.studio/v1
LLM_MODEL=gemma4:31b
```

`DASH_API_KEY` is accepted in place of `LLM_API_KEY`. Restart `python3 app.py` after you edit `.env`. You can also paste the key, endpoint, and model name in the Library tab. A key saved there overrides `.env`. Above those fields, a short "In use now" list shows the model chosen for chat, the endpoint host, whether the LLM is Ready, the booking is inactive, the key was rejected, or the model list is unreachable, the planner setting, and which keys are stored and where (`data/model.json` or a name in `.env`). A key appears only as its last four characters, and the one in use is marked. The list updates when you save or remove a key and when you pick another model. Chats, evaluation runs, and an imported CSV are written under `data/` on this machine and are not committed.

The server listens on this machine only, at `127.0.0.1`. Dash does not serve `gemma4:latest`; the model name is `gemma4:31b`. A model writes the summary only while a Dash booking for that model is running. When that booking is active, the Model menu is the live list from the endpoint and Library status says Ready. If the booking is inactive, the key is rejected, or the list does not load, status says Booking inactive, Key rejected, or Unreachable, and the hint says the names still in the menu are the last saved names, not the models available now. If the booking has expired, or the GPU instance is still starting, the answer stays the filtered counts and the status line under the left panel says the LLM did not respond. A booking failure is named there once, as Booking inactive, and is not repeated in the summary.

To check the filter and the six scored questions without starting the server:

```bash
python3 pipeline/hard_filter.py
python3 pipeline/check_accuracy.py
```

## Using the app

### Choosing a dataset

The Data menu at the left of the chat box shows which comment file answers come from, such as `UDS_Cleaned`, and lists every usable file with its comment count. To add a dataset, put a CSV in the project folder (next to `UDS_Cleaned.csv`) or in a `datasets/` folder you create there. The file format is the one in the collapsible “CSV format” note in Library:

- UTF-8 (a BOM is fine), a header row, one comment per row. Column names are not case-sensitive, and rows with a blank comment are skipped.
- Required: a comment column named `cleaned_text`, `response_text`, `response`, `comment`, `text`, or `answer` (the first of these found is used).
- Optional, for questions by group or year: `COLLEGE_DESC` or `college`; `CAMPUS_DESC` or `campus`; `STUDENT_LEVEL_DESC`, `student_level`, or `level`; `Year` (a number). Also read: `Dummy ID` / `id` / `response_id`, `DEGREE_DESC` / `degree`, and `word_count`. A missing column shows as “Not recorded”, so questions by that group find nothing.
- Example header: `Dummy ID,Year,COLLEGE_DESC,CAMPUS_DESC,STUDENT_LEVEL_DESC,cleaned_text`

A CSV without a comment column is left out of the list, and importing one in Library is refused. The menu reads the folder each time it opens, so a new file appears without a restart. A CSV imported in Library is listed too, marked “imported in Library”. Picking a file loads it, updates the sidebar and Library, and starts a new chat so answers from two files do not mix in one thread. The menu is unavailable while a question is being answered. The choice is saved in `data/dataset.json` and comes back after a restart. Each saved chat records its file name, shown in History and in an answer’s Details; opening a chat from another file says which file new questions will use.

The interface follows Northeastern’s black, white, and red brand, set in Lato. The opening screen greets Northeastern faculty by time of day, then lists sample questions grouped by whether the answer shows a bar chart, a comparison table, or no chart. The chart questions are the ones with a finding a reader can use: the leading reason, the yes/no split, comments that see no real advantage, the Northeastern name, undergraduates versus graduates, the change after 2020, and CPS versus CAMD. Salary and what employers say are not counted reasons in the survey item, but the screen still searches comments that mention those words, charts the reasons in those comments, and lets the LLM explain what can and cannot be said. A long model id is shortened on the button, and the full id sits on a second line in the list.

The Model menu in the chat box chooses which model writes the next summary. When the key and the booking work, those names are the live list from the endpoint, and the hint says so. If the endpoint marks some models ready, running, or booked, only those appear. If the saved model is not in that list, the menu selects the first listed model and says so in one sentence; the next question uses that model. If the list does not load, the menu keeps the last list saved on this machine, and for Dash with nothing saved it keeps `gemma4:31b`, `nemotron3:33b`, and `qwen3.8:27b`. The hint then says those are the last saved names, not the models available now. The sidebar stays in place while an answer scrolls, and only the history list scrolls when the list is long. Scope, stance, and the top three reasons sit in a narrow panel on the left as soon as a question is asked. One status line under that panel says whether the LLM answered and whether the checks passed; Details opens the model name and each check, and it opens by itself when a check fails. The summary, then the chart, then the quotations fill the remaining width beside it. A new answer appears a few words at a time. People who prefer reduced motion see the full answer at once. The sidebar keeps the conversation. After the first answer is saved, the answer returns first; a short title is written in the background, the way a chat app names a thread. If the model does not answer, the call is tried once more, and the title stays the question. The same one retry applies to the answer itself. If the host says the model is still starting, that retry waits a few seconds. A year outside 2016–2026 is refused. A topic the survey does not count as a reason, such as salary or employers, is answered only from comments that mention it, with chart titles that name the topic. Wording such as “what’s” and “most cited benefit” asks for the counted reasons, and a close misspelling of undergraduate or graduate still selects that level. A known reason next to an uncounted topic, such as co-op pay, is refused as well. The bare word law is not the law school. A year in the question is part of the slice name. Two campuses, or two named years in a comparison, are both counted. A comparison shows quotations from both groups. New chat starts a fresh thread and leaves the previous one in History. Delete removes that record. Chats are stored in `data/chats.json` on this machine (the 50 most recent).

## Evaluation

The Evaluation tab scores models on the same six questions as `python3 pipeline/check_accuracy.py`. The record follows [Inspect](https://inspect.aisi.org.uk/eval-logs.html), the open-source evaluation log from the UK AI Security Institute: one dataset, one solver, and scorers that mark each sample correct (`C`) or incorrect (`I`).

| Inspect piece | In this app |
| --- | --- |
| Dataset | The six questions in `pipeline/check_accuracy.py` |
| Solver | `pipeline.chat.reply` |
| Scorers | Numbers, quotations, and the refusal line |
| Eval log | `data/evals.json` |

Filtered counts can sit in the same table as one or more models, so every result uses the same questions and the same checks. A model is called once per question. A call that fails is scored incorrect. Up to four models can run together, and the twenty most recent runs are kept. Click a Pass or Fail cell to read the paragraph and the three checks.

## What the hard filter does

| Bucket | Meaning | Later model use |
| --- | --- | --- |
| Set aside | Non-response (`n/a`, “no comment”) | Drop |
| Position only | Yes, no, or unsure, with no reason | Headcount only |
| Short reason | A label such as “co-op” or “yes, because of co-op” | Keyword tally only |
| Explanation | At least a short explanation | Embed, retrieve, quote |

Rules live in `pipeline/hard_filter.py` and are checked with `python3 pipeline/hard_filter.py`.

## Check an answer

Each answer starts with three counted passes — scope, stance, and reasons — and then one summary paragraph of two to four sentences. The paragraph is written by the LLM from those figures only, including Compare gaps when two groups are shown. It answers the question first and uses only a few figures, because the counts are already on screen. When the LLM is unavailable, the paragraph is the filtered headline. A count, a comparison, or a reason ranking also shows a small chart or table from those same figures; focused reasons and mention topics appear in the chart title. A single caveat line appears only when support is thin or the figures count mentions. The accuracy checks, shown behind Details in the status line, test whether every number is in the filtered counts, whether each quotation matches an explanation, and whether a thin slice is refused. The same checks run in the terminal. `python3 pipeline/check_accuracy.py` checks six evaluation questions against the filtered file, plus extra wording cases in the terminal. The six are the leading reason, the yes/no split, one comparison, one dissent theme, law in 2016, and salary as a mention topic.

Add `--llm` to score a live summary against that same packet. A number in the summary has to appear in the packet, a marked quotation has to be one of the packet quotations, and an insufficient slice has to be refused. To score one saved paragraph:

```bash
python3 pipeline/check_accuracy.py --question "What is the main reason students feel they have an advantage?" --text "Students name co-op in 8,909 explanations."
```

## Question planner (optional, off by default)

The rule parser in `pipeline/answer.py` reads each question into groups, years, and reasons. It misses typos (“enginering”), synonyms (“perks”, “upper hand”), “Boston campus”, “before 2020, what changed”, “by college”, and questions with two parts. `pipeline/planner.py` can ask the LLM to read the question instead. The model sees only the question and the allowed names (colleges, levels, campuses, 2016–2026, the nine reason ids, and the refusal reasons), never a comment. It returns a JSON plan. Each field is checked against those lists and against the words of the question, so a group, year, or reason the question does not name is dropped. The same counts, quotations, chart, and accuracy checks then run on that plan, and the LLM still writes only the summary.

Turn it on in `.env` and restart the server:

```
LLM_PLANNER=hybrid
```

| Value | What happens |
| --- | --- |
| `off` (default) | Rules only. Same answers as before. |
| `hybrid` | Rules first. The planner is asked only when the rules refuse (other than a year outside 2016–2026), fall back to comments that mention a word, or leave a word they cannot place. |
| `on` | The planner reads every question. |

If the planner call fails, times out (15 seconds), returns something that is not JSON, or has no key, the rules answer is kept. A plan that names nothing cannot overturn a rules refusal, so nonsense text stays refused. The planner can also refuse a question about a kind of student the file has no field for, such as international or first-generation students. A planner setting is read from `.env` only and is not saved from the Library tab. To compare the three readings on about 50 questions, with latency, fallback, and live summary checks:

```bash
python3 scripts/compare_planner.py --runs 3 --summaries 30
python3 scripts/compare_planner.py --fallback
```

## Stages after this

1. Embed the explanation bucket with a small local model (`bge-small-en-v1.5` or MiniLM), after collapsing duplicate wording. Cluster, and split the co-op cluster.
2. Use a model to name clusters from sample quotations, then to write the Ask paragraph from the counts and quotations this screen already builds. If the slice is thin, the model has to say so.
3. Evaluate on a question list written with UDS. Check every quotation and every refusal.

Stance should stay a lexicon (plus a checker on the unlabeled explanations). Sentiment is the wrong label for this item. Do not send every row to a generative model. Full classification was left to the parallel team in the proposal; if those labels arrive, this screen should consume them.

The same outline is on the Stages tab in the app.
