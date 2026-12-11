# How to use this app

This is a chat for one Northeastern graduating-student survey. Students were asked:

> Do you feel Northeastern students have any advantages over non-Northeastern peers? Please explain.

You ask a question in plain English. The app counts the comments that fit, shows a short answer, a chart when that helps, and a few of the students' own words. It does not make up numbers. If the comments cannot answer the question, it says so in the first sentence.

The page only works on this computer. Open it at [http://127.0.0.1:8787](http://127.0.0.1:8787). If that page does not load, the app is not running yet. The short start steps are at the end of this guide.

## What you see

On the left:

- **New chat** starts a fresh conversation. Older ones stay in **History**.
- **Chat** is where you ask questions.
- **Library** is where a file of comments is loaded, and where a connection to a writing model is saved.
- **Evaluation** is a test screen for staff. You can ignore it for everyday questions.
- **Hide menu** tucks the left side away. Click the red N to bring it back.

The first screen says good morning, good afternoon, or good evening, then shows the survey question and some example questions. Click any example to ask it.

At the bottom of the chat:

- Type your question in the box and press Enter, or click the arrow.
- **Data** is which file of comments is being used. The usual file is the cleaned graduating-student survey.
- **Model** is who writes the short paragraph. If it says **Counts only (no LLM)**, there is no writing model connected. You still get a real answer, written from the counts.

## What an answer looks like

An answer has three parts.

1. **A short paragraph.** This is the answer in sentences. With no writing model, it is built from the counts. With a model connected, the model writes those sentences from the same counts. It is not allowed to invent a figure.
2. **A chart or table**, when the question is about a count, a comparison, or the reasons students give. A question the comments cannot answer has no chart.
3. **A few quotations.** These are real comments, copied word for word. A very long one is cut off with an ellipsis.

A panel beside the answer can show who was counted, how many said yes or no, and the top reasons. **Hide details** closes that panel. The choice is remembered.

Under the panel, one line says whether a writing model answered and whether the checks passed. **Details** opens the checks. Open it if a number looks surprising. If a check fails, the app shows the counted answer instead of a paragraph it could not verify.

## Questions that work well

Ask one thing at a time.

**How many said yes or no**

- How many say yes, and how many say no?
- What percent say yes in CPS?

The chart is a ring. Yes is red, no is black, and mixed or unsure answers are grey.

**Why students feel they have an advantage**

- What is the main reason students feel they have an advantage?
- What do students say about the Northeastern name and reputation?
- Where do students say there is no real advantage?

The usual reasons the app counts are co-op and internships, work experience, the alumni network, the Northeastern name, hiring and the resume, location and other campuses, no real difference, cost or stress, and faculty and courses.

**One group of students**

You can name a college, a level, a campus, or a year.

- What do Khoury students say?
- What do undergraduate students in Bouvé say?
- What do law students in 2016 say?

Colleges, in the words people usually type:

| You can say | Who that is |
| --- | --- |
| Khoury, CCIS, computer science, CS students | Khoury College of Computer Sciences |
| Engineering, COE | College of Engineering |
| D'Amore, McKim, business school, business students, the business college | D'Amore-McKim School of Business |
| Bouvé or Bouve | Bouvé College of Health Sciences |
| College of Science, science students | College of Science |
| CSSH, social sciences | College of Social Sciences and Humanities |
| CAMD | College of Arts, Media and Design |
| CPS, professional studies | College of Professional Studies |
| Law school | School of Law |

A close misspelling is fine. "Dmore McKim" and "the buisness college" are still D'Amore-McKim. "Enginering" is still Engineering.

"Business students" means students in D'Amore-McKim. "What do students say about business?" is different. That searches comments that use the word business. It does not limit the answer to one college. The same is true of science: "science students" is the College of Science, and "about science" is a word search.

"Law students" means the law level. The word law by itself, as in "copyright law," does not.

Years in this file run from 2016 through 2026. Campus is not reliable before 2023, and the answer says so when a question is about campus.

**Two groups**

A comparison needs two named groups. One group, or "how do students compare?" with nobody named, is refused.

- How do undergraduate and graduate students differ?
- How do CPS and CAMD students differ?
- How do business and engineering students compare?
- How do Boston and Seattle students compare?
- What do 2024 and 2025 graduates say about co-op?

**Change over time**

- What changed in the reasons after 2020?
- How has the yes share changed each year from 2016 to 2026?

"From 2018 to 2020" and "between 2018 and 2020" mean those years only, not every year before or after.

**Every college, year, level, or campus**

- Which college had the most responses?
- Which college said yes the most?
- What is the yes share by level?
- Give me yes and no count as per colleges

A group with fewer than 20 comments is listed as not enough to rank. College, level, and campus charts show at most 10 groups and say how many more there are. A year chart shows every year.

## After an answer

The app may suggest another question under the answer. You can also type your own.

To see more of the comments from the answer you just got, ask for them in the same chat. For example: "Show me those comments" or "Show 5 more examples." You can ask for up to 8. Those comments come from the same group as the previous answer. A brand-new question is answered on its own.

To fix the last question, click the pencil beside it. Edit the words, then press Enter. Shift+Enter adds a line. Escape cancels. The new answer replaces the old one.

**New chat** keeps the old conversation in History and starts a blank one. History keeps the 50 most recent chats. To remove one, click Delete on that row. The row asks "Delete this chat?" Cancel leaves it. Delete removes it.

## What this app will not answer

It only knows what is in the comment file. It says so, in the first sentence, when it cannot answer. Common cases:

- **A number the survey never asked for.** Salary, GPA, and hiring rate are refused. You may still see how many comments mention the word, and a few of those comments. There is no chart. Example: "What is the average starting salary?"
- **A year outside 2016–2026**, such as 2015.
- **A comparison with only one group.** Name two colleges, two levels, two campuses, or two years.
- **Too few comments** in the group you asked about.
- **A kind of student the file does not record**, such as international students or first-generation students.
- **Race or gender.** Those columns are never loaded.

A topic that is not one of the counted reasons, such as what employers say, is answered from the comments that mention that topic. The chart title says so. Those figures are not a counted survey answer.

## If the writing looks thin

That is expected when no model is connected. The counts, the chart, and the quotations are still the real figures from the file.

When a model is connected, it only writes the paragraph. The counts do not come from the model. If the model is unavailable, or its booking is inactive, the status line says so and you still get the counted answer.

The model menu is there for people who maintain the connection. You do not need to change it to ask a question.

## A different survey

Staff can load another survey from **Library**, under **Add a new survey**. The file stays on this computer.

Use a spreadsheet saved as CSV or Excel, 50 MB or smaller, with one row per response and a header row. One column must be the written comments.

1. Click **Upload a survey file** and choose the file.
2. Check the survey name, and type the question exactly as people saw it.
3. Choose the question type: yes/no plus an explanation, an open question, or a rating plus an explanation.
4. Check what each column is. Comment is required. Year and up to three group columns, such as college or campus, are optional. Anything that looks like race, gender, ethnicity, or sex is left out and cannot be turned on.
5. Click **Use this survey**.
6. Approve the themes to count. The app suggests topics from the words people used. Rename one, edit its keywords, reject it, or merge it into another. Click **Save themes**. Until a theme is approved, answers can only say how many comments there are.

Then go back to **Chat**. The Data menu shows the new name.

To return to the graduating-student survey, pick it in the Data menu. Switching files starts a new chat so answers from two files are not mixed.

## If the page will not open

Someone has to start the app on this computer and leave that window open.

1. Open the project folder.
2. In a terminal there, run `python3 app.py`.
3. Open [http://127.0.0.1:8787](http://127.0.0.1:8787).
4. To stop it, click that terminal and press Control-C.

The address is only for this computer. It is not a public website.
