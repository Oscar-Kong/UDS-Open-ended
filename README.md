# UDS open-ended prototype

A local viewer for one Northeastern graduate survey item:

> Do you feel Northeastern students have any advantages over non-Northeastern peers? Please explain.

The proposal asks for a chatbot that answers from these comments, shows quotations, and says when the evidence is not enough. This app is that chat, plus a library tab for the CSV and an evaluation tab for model scores. Answers use the hard-filtered comments. Without an LLM key, every answer is the filtered counts and quotations. With a key, the model writes only the short summary. A follow-up that asks to see the comments, quotes, or examples from the previous answer reuses that answer’s comments and can ask for a count, up to 8. A new question is answered on its own. The current endpoint is Dash at `https://api-llm.dashlab.studio/v1`, model `gemma4:31b`. When the key is accepted and a booking is active, the chat box lists the live model names from `GET /models` on that host. If the booking is inactive, the menu keeps the last names saved on this machine and says they are not available now. A key saved in Library overrides `.env`.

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

`DASH_API_KEY` is accepted in place of `LLM_API_KEY`. Restart `python3 app.py` after you edit `.env`. The Library tab keeps saved **LLM connections**: each is a name, an endpoint, a model name, and a key, so Dash, Gemini, and a local Ollama can all be stored and switched without retyping. An "Active connection" dropdown picks which one answers; **Add** makes a new one, **Delete** removes the current one (the last one cannot be deleted), and the form below edits whichever connection is active. A line under the dropdown labels the active endpoint: a `localhost` or `127.0.0.1` endpoint reads "Runs on this laptop. Quotes and counts stay on this machine.", any other endpoint reads "Sends quotes and counts to an outside service." The chat Model menu lists models from the active connection. On first run the setting already in `.env` (or the old `data/model.json`) is migrated into a connection named "Default", so nothing is lost. The active connection overrides `.env`. Above the dropdown, a short "In use now" list shows the model chosen for chat, the endpoint host, whether the LLM is Ready, the booking is inactive, the key was rejected, or the model list is unreachable (or has no key), the planner setting, and the saved keys by name. A key appears only as its last four characters, and the one in use is marked. The list updates when you switch, save, or remove a connection and when you pick another model. Connections live in `data/connections.json`; chats, evaluation runs, and an imported CSV are written under `data/` on this machine and are not committed.

The server listens on this machine only, at `127.0.0.1`. Dash does not serve `gemma4:latest`; the model name is `gemma4:31b`. A model writes the summary only while a Dash booking for that model is running. When that booking is active, the Model menu is the live list from the endpoint and Library status says Ready. If the booking is inactive, the key is rejected, or the list does not load, status says Booking inactive, Key rejected, or Unreachable, and the hint says the names still in the menu are the last saved names, not the models available now. If the booking has expired, or the GPU instance is still starting, the answer stays the filtered counts and the status line under the left panel says the LLM did not respond. A booking failure is named there once, as Booking inactive, and is not repeated in the summary. When a call fails for another reason, Details under that line names the plain cause: a key the endpoint refused, a model name it did not accept, an endpoint it could not reach, a timeout, or rate limiting (HTTP 429). The key is never shown. Gemini (`generativelanguage.googleapis.com`) is sent a short reasoning setting and extra reply room so its thinking does not eat the answer; a local Ollama endpoint (`localhost`) is given a longer first-call timeout while it loads the model, and the panel shows “Loading the local model…”. Only Dash is sent its `think:false` option.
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

The interface follows Northeastern’s black, white, and red brand, set in Lato. The opening screen greets Northeastern faculty by time of day, then lists sample questions grouped by whether the answer shows a bar chart, a comparison table, or no chart. The chart questions are the ones with a finding a reader can use: the leading reason, the yes/no split, comments that see no real advantage, the Northeastern name, undergraduates versus graduates, the change after 2020, and CPS versus CAMD. Salary and what employers say are not counted reasons in the survey item. A question about what employers say is answered from the comments that mention employers, with a chart of the reasons in those comments. A question that asks for a figure the survey never measured, such as an average starting salary, a hiring rate, or a GPA, is refused in its first sentence (“This survey doesn't include salary data, so I can't give an average starting salary.”), followed by how many comments mention the word. It has no chart; quotations that mention the word are still shown. When the key and the booking work, the Model menu is the live list from the endpoint. If the payload marks some models ready, running, or booked, only those appear; otherwise every name from the endpoint stays. If the saved model is not in that live list, the menu selects the first listed model and says so in one sentence, and the next question uses that model. A long id is shortened on the button, and the full id sits on a second line in the list.

The Model menu in the chat box chooses which model writes the next summary. When the key and the booking work, those names are the live list from the endpoint, and the hint says so. The model selected in the menu is the model the next question sends. If the list does not load, the menu keeps the last list saved on this machine, and for Dash with nothing saved it keeps `gemma4:31b`, `nemotron3:33b`, and `qwen3.8:27b`. The hint then says those are the last saved names, not the models available now. The sidebar stays in place while an answer scrolls, and only the history list scrolls when the list is long. Scope, stance, and the top three reasons sit in a narrow panel on the left as soon as a question is asked. One status line under that panel says whether the LLM answered and whether the checks passed; Details opens the model name and each check, and it opens by itself when a check fails. The summary, then the chart, then the quotations fill the remaining width beside it. A new answer appears a few words at a time. People who prefer reduced motion see the full answer at once. The sidebar keeps the conversation. After the first answer is saved, the answer returns first; a short title is written in the background, the way a chat app names a thread. If the model does not answer, the call is tried once more, and the title stays the question. The same one retry applies to the answer itself. If the host says the model is still starting, that retry waits a few seconds. A year outside 2016–2026 is refused. A topic the survey does not count as a reason, such as salary or employers, is answered only from comments that mention it, with chart titles that name the topic. Every answer the comments cannot give starts with “I can't answer this from these comments because…” and the reason in plain words: a year outside the file, too few comments, no comment using that word (check the spelling), or a comparison without two named groups. Wording such as “what’s”, “most cited benefit”, and “how do students rate co-op” asks for the counted reasons. A misspelled word the parser reads is corrected: a college, campus, level, reason, or comparison word (“enginering”, “seatle”, “undergradutes”, “netwroking”), or a common word from the comments (“salery”). Words of five or six letters can be one letter off, longer words two; shorter words, numbers, known words, and words that are common in the comments (such as “internal”) are never changed, and two equally close targets are left alone. Details under the answer lists each correction, for example Read “enginering” as “engineering”. “Boston campus” is read as the Boston campus. A known reason next to an uncounted topic, such as co-op pay, is refused as well. The bare word law is not the law school. A year in the question is part of the slice name. Two campuses, or two named years in a comparison, are both counted. A comparison shows quotations from both groups. Quotations are chosen by `pipeline/retrieve.py`: inside the counted slice, explanations that match the question's reason cues are ranked by BM25 (a standard search-ranking formula) on the question's own words plus those cues, then picked so no two are near-copies (60% or more of their words shared) and, where possible, each comes from a different college. Retrieval only orders quotations; it never changes a count. A quotation is shown word for word with its comment id (one past 417 characters is cut with “…”). The last question in a chat can be edited with the pencil button beside it (shown when no answer is pending): the question opens in place, Enter resends, Shift+Enter adds a line, and Escape cancels; the new answer replaces the old one. On the server, the server swaps that question and its answer for the new ones in one step, so the chat keeps the same number of messages, and the title stays unless it was just the old question. Each History item shows the model that wrote its last answer in short form (or Counts only) and the day; hovering or tabbing to it shows the full title, the full model name, and the date and time. With no LLM key the Model menu reads “Counts only (no LLM)” and cannot be opened until a connection with a key is active; history and the status line say the same. The ask bar spans the whole chat area, starts one line tall, and grows to about four lines; the Data and Model menus and the send button sit on the row below it, and they are the only place the data and model are shown. The sidebar footer is one line saying where quotes go. The results rail beside an answer has its own light panel with a thin border. It leaves out what the main chart already shows (a donut hides Stance, a reasons chart or table hides Reasons, a breakdown keeps only Scope), and Hide details collapses it on every answer and is remembered. Section and chart titles sit on a black bar. The status line sits below a thin divider. Summaries and quotations are justified with hyphenation; numbers in tables are right-aligned. Summaries are 3 to 4 sentences (a refusal 1 to 2). New chat starts a fresh thread and leaves the previous one in History. Delete removes that record. Chats are stored in `data/chats.json` on this machine (the 50 most recent).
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

Each answer starts with three counted passes — scope, stance, and reasons — and then one summary paragraph of two or three sentences, written as a short brief for a university leader. The paragraph is written by the LLM from those figures only, including Compare gaps when two groups are shown. It uses plain words: no statistics terms such as points, share, slice, or respondents, and no opinion words such as surprising or notably. Differences are said in everyday words with both values, for example “Graduate students were less likely to say yes than undergraduates: 49% vs 75%.” Every number is written as digits. A summary that spells a number out in words is asked for once more; if the second one does too, the counted headline is shown and the status line says the LLM summary was not used. The counted headline (shown when there is no key) follows the same rules. It answers the question first and does not repeat figures the side panel or chart already shows; it uses at most one figure, such as a gap between two groups. Before it is shown, the paragraph is cleaned: bullets and headings are removed, a repeated sentence is dropped, and anything past four sentences is cut. When the LLM is unavailable, the paragraph is a 2-3 sentence summary built from the counts (fallback_summary): the headline, the main supporting fact or difference, and an optional line of context, in the same plain words. A count, a comparison, or a reason ranking also shows a small chart or table from those same figures; focused reasons and mention topics appear in the chart title. A yes/no question shows a donut in Northeastern colors (yes red, no black, mixed and unsure in greys) with a legend; the side panel shows the same donut for each group. A single caveat line appears only when support is thin or the figures count mentions. The accuracy checks, shown behind Details in the status line, test whether every number is in the filtered counts, whether each quotation matches an explanation, and whether a thin slice is refused. The Numbers check also fails a number written in words above ten, because it cannot be checked, and the refusal check requires the first sentence to say the question cannot be answered.  Five checks can fail a summary. **Numbers**: every figure, single digits included, must be a counted figure in what the writer is given (the counted lines, notes, scope, chart title, and group labels); a percent must appear there as a percent and a count as a count, and a year only counts as a year, so a quote id, a comment's word count, or a year label cannot pass as a figure. **Names**: any college, level, campus, year, or reason the summary names must be in the packet. **Claims**: “leading”, “most common”, “most said yes”, “highest”, and “lowest” must match the counts, and in a comparison or breakdown, higher, lower, more, fewer, rose, and fell must point the right way. **Quotations**: each quotation must be an explanation from the slice it is shown for, not just somewhere in the file. **Slice**: the refusal rules. If the LLM summary fails one, it is asked once more with the failed check and its reason; if the second summary fails too, the counted summary is shown and Details says which check failed. Two more lines, Brevity and Language, are notes and never failures. Brevity appears when the summary runs past three sentences, repeats a sentence, or restates figures from the side panel or chart (more than one, or more than the two values of a comparison). Language appears for statistics words, opinion words, or an exclamation mark. The same checks run in the terminal. `python3 pipeline/check_accuracy.py` checks six evaluation questions against the filtered file, plus extra wording cases and pasted-summary cases (brevity, repeats, bullets, refusals, numbers in words, language, an invented number) in the terminal, plus a check that every counted headline follows the language rules and a check of the retry for numbers in words. The six are the leading reason, the yes/no split, one comparison, one dissent theme, law in 2016, and the average starting salary, which must be refused with no chart.

Add `--llm` to score a live summary against that same packet. A number in the summary has to appear in the packet, a marked quotation has to be one of the packet quotations, and an insufficient slice has to be refused. To score one saved paragraph:

```bash
python3 pipeline/check_accuracy.py --question "What is the main reason students feel they have an advantage?" --text "Students name co-op in 8,909 explanations."
```

## Question planner (optional, off by default)

The rule parser in `pipeline/answer.py` reads each question into groups, years, and reasons. It misses synonyms (“perks”, “upper hand”), “before 2020, what changed”, and questions with two parts.

College names come from the survey profile, including the short names people type: Khoury, CCIS, CS, engineering, COE, D'Amore-McKim, business school, Bouvé, the College of Science, CSSH, CAMD, CPS, and law school. A close misspelling counts too (dmore for D'Amore, buisness for business). “Business students”, “the business college”, “business and engineering”, “buisness”, and “dmore mckim” select D'Amore-McKim. “Science students” and “science and engineering” select the College of Science. A topic question such as “what do students say about business?” stays a search of comments that mention that word. “What is the average starting salary?” stays the salary refusal.

**Breakdown questions.** “Which college had the most responses” and “which year had the most comments” rank groups by how many comments they have. “Which college said yes the most”, and a question such as “give me yes and no count as per colleges”, “how has the yes share changed each year”, “by level”, or “across campuses”, rank or chart the yes share. A yes-share breakdown is: a trigger word (each, every, all, per, by, as per, across), then the word college, year, level, or campus, read through the same typo rules (“by colege”). Only the grouping word counts, never a value, so “graduates of 2024” and “by graduate vs undergraduate” are not breakdowns, and “by the year 2024” names one year. The groups are the values in the file, and named groups in another grouping filter the rows (“by college at the Seattle campus”). Code counts each row: comments (non-responses set aside), yes, no, unsure, the yes share among comments that open with a clear answer, and the leading reason. A group with fewer than 20 comments shows “Not enough comments” and is not ranked. College, level, and campus show at most 10 rows and say how many more groups there are; a year breakdown shows every year in range. A campus breakdown leaves out comments with no campus recorded, says how many, and notes that campus is unreliable before 2023. Each answer gets the chart that fits its question: a yes/no question a donut, two groups two small donuts side by side (or a table when the question is about reasons), reasons horizontal bars, a breakdown by college, level, or campus one split yes/no bar per group sorted by the yes figure (groups with too few comments listed last in grey, with no bar), and a breakdown by year a line graph with each year’s value, a gap for a year with too few comments, and the first and last values written out. The counts behind a breakdown chart are under “Show the counts”. Refusals have no chart. Charts are drawn in plain SVG and HTML in Northeastern colours, carry a screen-reader description, and do not animate. The LLM gets a Breakdown block with each group’s comments, yes figure, and leading reason, plus the groups that were too small, cut by the 10-row limit, or had no campus recorded. Its 2–3 sentences name the highest and lowest group with both values (“Science had the highest share of students saying yes (75%), and CPS the lowest (34%)”), or for years the direction from the first year to the last (“The share of students saying yes fell from 78% in 2016 to 43% in 2026”), a sentence on the leading reason only if it differs, and the groups with too few comments. The no-key summary follows the same rules. The accuracy check fails a summary that names a group not in the block, calls the wrong group highest or lowest, or gets a year trend or value wrong. “From 2018 to 2020” and “between 2018 and 2020” are closed year ranges. `pipeline/planner.py` can ask the LLM to read the question instead. The model sees only the question and the allowed names (colleges, levels, campuses, 2016–2026, the nine reason ids, and the refusal reasons), never a comment. It returns a JSON plan. Each field is checked against those lists and against the words of the question, so a group, year, or reason the question does not name is dropped. The same counts, quotations, chart, and accuracy checks then run on that plan, and the LLM still writes only the summary.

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

## Local embeddings (optional, off by default)

Quotations are chosen by BM25 (see above) and need nothing extra. Local embeddings can reorder the top 20 of those candidates by how close their meaning is to the question. They only change which quotations are shown. They never change a count, and quotations stay explanations from the counted slice.

To turn them on:

```bash
pip install sentence-transformers
```

Then add this line to `.env` and restart `python3 app.py`:

```
EMBEDDINGS=local
```

`EMBEDDINGS_MODEL` picks another sentence-transformers model (the default is `sentence-transformers/all-MiniLM-L6-v2`). The model runs on this machine. The first run downloads the model files; comment text is never sent anywhere. There is no outside-endpoint option. Vectors are cached in `data/embeddings/` (git-ignored), so each comment is embedded once. If the setting is off, the package is missing, or the model fails, the app silently uses the BM25 order. `/api/settings` reports `embeddings` as `off`, `local`, or `unavailable`.

## Dataset profiles

Everything that belongs to one survey lives in a profile file: the survey question, which columns to read, the colleges, campuses, and levels with their other names, the year range, the reasons to count with their keyword patterns and review notes, the refusal wording, the start-screen questions, and whether sensitive columns (race, gender) may be used. The advantage survey's profile is `profiles/uds_advantage.json` and loads by default. A profile with a missing or wrong field is refused with a plain message naming the field.

Other surveys can be uploaded as a CSV or Excel (.xlsx) file, up to 50 MB. The file is kept only on this machine, under `data/uploads/`, which git ignores. A file that is empty, is not CSV or Excel, is too large, or has no column of written comments is refused with a plain reason.

After an upload, the Library shows every column with sample values and a best guess at what it is: the comments, the response id, the year, up to three group columns, or a rating. Confirm or change each guess. Columns that look like race, gender, ethnicity, or sex are never loaded.

Then choose the question type (yes/no + explain, open question, or rating + explain) and approve the themes to count. The app suggests themes from the words people use most, each with a count and three quotations; rename, edit the keywords, merge, or reject them. Only approved themes are counted. `THEME_NAMING=llm` in `.env` lets the active LLM connection suggest a theme name from at most 8 quotations; it is off by default, and a suggested name is used only after you approve it.

## How to add a new survey

For UDS staff. No code or command line is needed once the app is running (see Setup). Your file stays on this computer; it is never sent anywhere and never added to the project's code.

**Before you start.** Save the survey as a CSV (.csv) or Excel (.xlsx) file, 50 MB or smaller, with one row per response and a header row. It needs one column where people wrote their answers in sentences.

1. **Open the Library.** In the menu on the left, click **Library**, then scroll to **Add a new survey**.
2. **Upload.** Click **Upload a survey file** and choose your file (or drag it onto that box). After a moment you see how many rows and columns were read.
3. **Name it.** Under **1. Name the survey**, check the **Survey name** and type the **Survey question** exactly as respondents saw it. The app uses this wording in its answers.
4. **Choose the question type.** Under **2. Question type**, pick one:
   - **Yes/no + explain**: people answered yes or no and then explained (for example, "Did advising help you? Please explain."). The app counts yes and no.
   - **Open question**: people wrote freely (for example, "What would improve housing?"). There is no yes or no to count.
   - **Rating + explain**: people gave a number, such as 1 to 5, and explained. The app can give the average and count each rating.
5. **Confirm the columns.** Under **3. Confirm the columns**, each column shows three sample values and the app's best guess. Change a guess with its drop-down if it is wrong:
   - **Comment**: the written answers (required).
   - **Response id**, **Year**: optional.
   - **Group 1, 2, 3**: columns that split people into groups, such as school, level, or campus. Questions like "Compare by school" use them.
   - **Rating**: the number column (needed for Rating + explain).
   - **Do not use**: anything else, such as dates or notes.
   Columns that look like race, gender, ethnicity, or sex show **Not loaded** and cannot be changed. They are never read into the app.
6. **Click Use this survey.** The chat now answers from this survey. The Data menu above the chat box shows its name.
7. **Approve the themes.** Under **4. Approve the themes to count**, the app lists the topics people mention most, each with how many comments mention it and three example comments. For each one:
   - **Rename it** by typing in its name box.
   - **Edit the keywords** (separated by commas), then click **Update count** to see the new count and examples.
   - Set the drop-down to **Approve**, **Reject**, or **Merge into…** another theme (its keywords are added to that theme).
   Click **Save themes**. Only approved themes are counted. You can come back and change them at any time; **Suggest again** looks for themes afresh.
8. **Ask questions.** Click **Chat** and type a question, or click one of the sample questions. Good first questions: "What are the main themes?", "Compare by school", "Compare by year", and, for yes/no surveys, "How many say yes, and how many say no?". For rating surveys, try "What is the average rating?" or "What do low raters say?".

**What the messages mean**
- **"…is empty", "…is a .pdf file", "…larger than the 50 MB limit", "…has no column of written comments"**: the file could not be used. Check the file and upload it again.
- **"…looks like race, gender, ethnicity or sex…"**: that column is kept out of the app on purpose. Leave it as Not loaded.
- **"This survey doesn't include gender data, so I can't compare by gender."**: the question asks about a column the survey does not have or that is kept out (gender, race, ethnicity, or a column marked Not loaded).
- **Cancel** on the mapping screen deletes the uploaded file at once. A file uploaded but never confirmed is deleted after a day, the next time the app starts.
- **"Themes aren't set up for this survey yet"**: no theme is approved. The app gives only the number of comments (and yes/no counts for a yes/no survey) until you approve themes in step 7.
- **"This survey question isn't a yes/no question, so I can't count yes and no answers."**: you asked for yes/no counts on an open or rating survey.
- **"I can't answer this from these comments because…"**: the survey does not hold what the question asks for (for example, a group that is not in the file, or a year outside it). The rest of the sentence says why.
- **"…had too few comments to compare"**: a group has fewer than 5 comments, so it is listed but not ranked.
- **"Counts only (no LLM)"**: no AI model is connected, so the answer is written from the counts alone. Every answer shows **checks passed** when its numbers, names, and quotations match the counted data.
- **Evaluation tab: "The evaluation questions are written for the UDS advantage survey."**: the test questions there belong to the advantage survey. Switch back to it in the Data menu to run them.

**Remove a survey.** In Library > Add a new survey > Saved surveys, click **Delete** next to it. This removes its settings and its uploaded file from this computer and switches back to the advantage survey.

## Stages after this

1. Embed the explanation bucket with a small local model (`bge-small-en-v1.5` or MiniLM), after collapsing duplicate wording. Cluster, and split the co-op cluster.
2. Use a model to name clusters from sample quotations, then to write the Ask paragraph from the counts and quotations this screen already builds. If the slice is thin, the model has to say so.
3. Evaluate on a question list written with UDS. Check every quotation and every refusal.

Stance should stay a lexicon (plus a checker on the unlabeled explanations). Sentiment is the wrong label for this item. Do not send every row to a generative model. Full classification was left to the parallel team in the proposal; if those labels arrive, this screen should consume them.

The same outline is on the Stages tab in the app.
