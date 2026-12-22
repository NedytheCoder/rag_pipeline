# RAG pipeline: does it get better?

**The goal:** build a simple RAG pipeline, measure how good it is (the **baseline**), then try different ways to improve it and see which ones really raise the score.

A RAG pipeline has two parts. We score both:

| Part | What it does | How we score it |
|---|---|---|
| **Retrieval** (the R) | Finds the texts that match the question | MRR and nDCG (see part 4) |
| **Answer quality** (the G) | A model writes the answer from those texts | Not built yet |

The rule for every experiment: **same questions, same scores, change one thing, compare with the baseline.**

### Where we are now

| Step | Status |
|---|---|
| Build the baseline search | Done |
| Make a question set we can trust | Done. 1,000 clean questions, each with the sentence that proves the answer (part 3). |
| Make the notebook use the clean questions | Done |
| Score the baseline search on all 1,000 questions | Done. MRR 0.808, nDCG 0.833 (part 5) |
| Build answer writing | Not started |
| Score answer quality | Not started |
| Try ways to improve the pipeline | Started. Experiment 1, `ef_search`, is done: the scores stayed the same (part 9). |

---

## 1. What is in the project

| File | What it does |
|---|---|
| `rag_pipeline_original_data.ipynb` | The main notebook. It loads the data, makes the search database and runs the tests. |
| `helpers.py` | All the functions: the scoring, MRR and nDCG. No AI model is used for the scoring. |
| `clean_questions.csv` | The 1,000 clean questions and answers. This is the set we trust (part 3). |
| `clean_questions_changes.csv` | Every public question: was it kept, changed or dropped, and why. |
| `the_bank/` | The search database (Chroma). It is made by the notebook. |
| `questions.py` | A small script. It only prints the question list. |
| `config.py` | Chunk size 200 and overlap 50. **Not used yet.** |
| `main.py` | Empty starter file. **Not used.** |
| `data/`, `template.md` | Personal notes about people. **Not part of the search.** `data/` is not saved in git. |

Some packages are installed but not used yet: `gradio`, `langchain`. `openai` is only used to talk to Ollama.

---

## 2. How it works, step by step

1. Load the Wikipedia text from Hugging Face (`philschmid/easyrag-mini-wikipedia`, documents part).
2. Remove the copies. 3200 texts become **3196**.
3. Turn each text into numbers with the model `all-MiniLM-L6-v2`. Each text becomes a list of 384 numbers.
4. Save them in Chroma, in the folder `the_bank/`, in the table `za-collection`.
   If the table is already there, it is deleted and made again.
5. Ask a question. The question is turned into numbers the same way.
6. Chroma gives back the **5 closest texts**. It is fast because it does not look at every text, so sometimes it misses one (see `ef_search` in part 9).
7. Clean the texts: lower case, and turn every sign like `, . ? ( ) - '` into a space.
   (`self-educated` becomes `self educated`.)
8. Remove small words like "the", "is", "of" (the stopwords).
9. Score the 5 texts.

The questions come from `clean_questions.csv` (part 3 says why). The notebook loads all 1,000 with `pd.read_csv("clean_questions.csv")` and scores them together. For each text, we count how many of the evidence words are in it.

**After preprocessing the dataset and adding the evidence, there was no need to split the questions by answer (fact or yes/no). Evidence is used throughout.** Part 3 says why.

---

## 3. The questions, and why I rewrote them

### Why I switched

We started with the public question set from Hugging Face (918 questions). At first we trusted it.
Then we read every question next to the raw texts, and saw that we could not grade with it:

| Problem | Example |
|---|---|
| **Wrong answers** (17) | "For how long was Ford a member of the House of Representatives?" said "over eight years". The text says twenty-four years. |
| **Questions that don't say who they are about** | "Did his mother die of pneumonia?" Whose mother? |
| **Junk questions** | "What is the first word on the page?" |
| **"Not" questions** (22) | "Did he not die at the age of 55?" Here "yes" can mean two opposite things. |
| **Repeats** (42) | The same thing asked two times |
| **Yes/no questions in the fact group** (11) | "Did Uruguay host the first ever World Cup?" had the answer "yes, in 1930." |
| **Too many "yes" answers** (82%) | A model that always says "yes" would look very good |

**The reason in one line:** if the answer key is wrong, the score is wrong. Then we can't tell if a change really made the pipeline better.

### What I did

1. Read all 918 questions next to the raw texts.
2. Made every yes/no answer exactly "yes" or "no".
3. Left the facts alone, unless the answer was wrong, had extra text, or did not fit the question. (The words of 135 fact answers changed.)
4. Put the name in the question. "his mother" became "Abraham Lincoln's mother".
5. Dropped 55 questions: 42 repeats and 13 that could not be fixed.
6. Wrote 137 new questions from random texts, to get to 1,000. Most of the new yes/no ones have the answer "no".

What happened to the 918 public questions:

| Left alone | Only tidied (dots, spaces) | Changed | Dropped |
|---|---|---|---|
| 264 | 190 | 409 | 55 |

What is in the clean set:

| | Fact | Yes/no | Total |
|---|---|---|---|
| From the public set | 458 | 405 | 863 |
| New | 75 | 62 | 137 |
| **Total** | **533** | **467** (338 yes, 129 no) | **1,000** |

### Who did it

| Who | What they did |
|---|---|
| **Claude**, model `claude-opus-5-6`, effort level **max** | Read, fixed and wrote the questions, checked them, and added the `evidence` column (22 December 2026) |
| **The project owner** (a person) | Checked 20 random questions by hand, to be sure |

### How it was checked

- **Blind check:** the answers were hidden, and Claude answered again from the text only. It did all 467 yes/no questions and 280 of the 533 facts. It found no wrong answers. One question was reworded, because the text only hinted at the answer.
- **Score check:** every right text that the search found gets 0.5 or more from `rr` (1,084 of 1,084).
- **Id check:** every id in `doc_ids` points to the right raw text.
- **Evidence check:** all 1,252 pieces in `evidence` are exact copies from the raw texts.
- **Search check:** the search sometimes finds a text that is not on our list. It can be wrong, or it can be right and just missing from the list. Claude checked about 700 of these texts. 46 were right, so they were added to `doc_ids` and `evidence` (38 questions).
  Example: for "Are elephants mammals?" our list only had "Elephants are mammals…". The search found "Elephants… are a family… in the class Mammalia". That is right too.
- **Hand check:** I checked 20 random questions.

### What is in `clean_questions.csv`

| Column | What it is |
|---|---|
| `question` | The question |
| `ground_truth` | The right answer |
| `type` | `fact` or `yes_no`. Only to look things up, the scoring does not use it. |
| `doc_ids` | The id of the raw text (or texts) that holds the answer. These are the same ids as in `the_bank/`. |
| `evidence` | The exact sentence that proves the answer, copied letter for letter from the raw text |

How to read `evidence` (every one of the 1,000 questions has it):

| What you see in the cell | What it means | Example |
|---|---|---|
| Just a sentence | That sentence (or a few in a row) is the whole proof | "Lincoln's formal education consisted of about 18 months of schooling." |
| Sentences with `[OR]` between them | Each sentence is enough on its own | "…the sixteenth President…" `[OR]` "…elected as the 16th President…" |
| Sentences with `[AND]` between them | You need all of them | "In 1834, he formed a law partnership…" `[AND]` "In 1846, he founded the private University of Buffalo…" |

**Why we need `evidence` and not only ids:** when we cut the texts into chunks, the chunk ids change every time. A document id only says "right document", not "right part". The sentence stays the same. After chunking, we check how much of the sentence is in each chunk.
It works for yes/no questions too, because it looks for the proof, not for the word "yes" or "no".

### Why we don't split the questions by answer anymore

At first there were two question sets, split by answer: fact questions and yes/no questions. We needed that, because we looked for the **answer** in the text.

After preprocessing the dataset and adding the `evidence`, there was no need to split by answer. We look for the **evidence** now, and every question has it.

| | Before: look for the answer | Now: look for the evidence |
|---|---|---|
| "How long was Lincoln's formal education?" | "18 months" is in the text, so it works | The sentence is in the text, so it works |
| "Was Abraham Lincoln the sixteenth President of the United States?" | "yes" is not in the text, so an AI had to grade it | The sentence is in the text, so it works |
| Question sets | 2 | 1, with all 1,000 questions |
| Functions | One group for facts, one group for yes/no | One group for everything |

### Be careful

- The same model wrote the questions and did the big check. 20 questions checked by hand can find a big problem, but not a rare one.
- The answers are right **according to the texts**. Most texts are from around 2007, so some things are different today.
- Our list of right texts may still miss a few. `doc_ids` and `evidence` only have the texts we found. Another text can say the same fact in other words ("in the class Mammalia" and not "mammals"), and that makes it hard to find. If one is missing, `rr` can give a right text a low score, and then that question's score is too low.

---

## 4. The functions in `helpers.py`

| Function | What you give it | What you get back |
|---|---|---|
| `results(query, sbert, collection)` | One question | The 5 closest texts, cleaned. Each one is `(id, [text])`. `rr` and `dcg` need this list. |
| `rr(results, evidence)` | 5 cleaned results and the evidence | A score for each result, from 0 to 1. 1 means all the evidence words are in it. |
| `mrr(q_and_a_items, sbert, collection)` | All the questions with their evidence | One MRR number for all of them |
| `dcg(results, evidence)` | 5 cleaned results and the evidence | The nDCG of **one** question |
| `ndcg(q_and_a_items, sbert, collection)` | All the questions with their evidence | The average nDCG |
| `ef_search_experiment(ef_values, q_and_a_items, sbert, chroma_client)` | A list of `ef_search` values and all the questions | The MRR and nDCG for each value (part 9) |

How `rr` reads the marks in `evidence`:

| Mark | What `rr` does |
|---|---|
| `[OR]` | Scores each sentence on its own and keeps the best score |
| `[AND]` | Ignores the mark, so all the sentences count as one long one |

### Simple meaning of the scores

- **MRR**: Where is the first good result? 1st place = 1 point. 2nd place = 1/2. 3rd = 1/3. None = 0. Then take the average.
- **nDCG**: Are **all** the good results near the top? 1 = the best order. Lower = good results are too far down.
- A result is "good" if it has **at least half** of the evidence words (0.5). In nDCG, a result with less than half counts as 0.

### Why 0.5 and not 1

Many answers are just yes or no, but we don't score the answer. We score how much of the **evidence sentence** is in the text, and that can be any number from 0 to 1.

With 1, every evidence word must be in the text. That breaks when chunking cuts a sentence in two. For example, the chunk "…he represented the Alton & Sangamon Railroad i" proves the answer, but it only gets 0.67.

| All 1,000 questions | 0.5 | 1 |
|---|---|---|
| MRR, whole texts | 0.808 | 0.795 |
| MRR, 200-character chunks (rough side test) | 0.775 | 0.587 |
| Questions that can pass at all with chunks | 996 | 743 |

For whole texts, 1 works too. But every experiment needs the same number, so we use 0.5 for all of them.

---

## 5. Baseline scores

These are the scores to beat. Every improvement will be compared with them.

Baseline setup: whole texts (no chunking), `all-MiniLM-L6-v2`, Chroma with `ef_search` 100 (the default), top 5 results, no reranking.

**On the clean questions.** This is the baseline we will use:

| Part | Questions | MRR | nDCG |
|---|---|---|---|
| Retrieval, all questions | 1,000 | **0.808** | **0.833** |
| Answer quality | – | not built yet | – |

Before we put all the questions together, the scores were 0.766 / 0.798 for fact and 0.855 / 0.873 for yes/no (MRR / nDCG). It's the same search, just counted in two groups.

**Old scores, on the public questions.** Don't compare these with new scores, because the questions are not the same:

| Part | Questions | MRR | nDCG |
|---|---|---|---|
| Fact questions, first version | 508 (2 skipped) | 0.64 | 0.71 |
| Fact questions, after 11 yes/no questions were moved out | 497 (2 skipped) | 0.65 | 0.71 |
| Yes/no questions | 408 | never run on all of them | – |

### What the new scores tell us

Where is the first good text?

| 1st place | 2nd to 5th place | Not in the top 5 |
|---|---|---|
| 723 of 1,000 | 215 | 62 |

- Both scores together take about **40 seconds**, because no AI model is used.
- nDCG is higher than MRR because it is softer: 2nd place gets 0.63 points in nDCG, but only 0.5 in MRR.
- The scores are about **0.01 too high**. Some texts are about the same topic and share half of the evidence words, but don't prove the answer (124 of the 5,000 texts we found). In a test with 200-character chunks it was also about 0.01, so comparing is still fair.

### A trap in the old public questions

The "." must be taken off short answers first (the old notebook code did this). If not, 56 answers like "yes." stay in the fact list. They almost never match, and the scores drop to a wrong 0.58 and 0.65.

---

## 6. Things we found

| What we found | Why it matters |
|---|---|
| In the public questions, **2** fact answers become empty after removing stopwords: "they did" and "(what?)" | These 2 are skipped. MRR was the average of the other 508. The clean questions have none of these. |
| A skipped question does **not** count as 0 | If it counted as 0, the score would look worse for no real reason. |
| `rr()` returns `[]` (an empty list) when there is no evidence to check | `mrr` and `dcg` use this to know when to skip. |
| An early version of `rr()` printed "There were 38 questions…" | That was a bug. The number was really "answer words found in result 5". It is fixed now. |
| Joined words like `self-educated` and `Lincoln's` did not match before | Now all the signs are in one list, and each one becomes a space, so the words split. |
| The same code can give a tiny different score after the database is built again (MRR from 0.8075 to 0.8081 in our tests) | Chroma's search is fast but not perfect. After a rebuild, 0 to 2 of the 1,000 questions can get a slightly different top 5. So a change this small is not a real improvement. With `ef_search` 400 or more, this did not happen in our test (part 9). |
| When you change `ef_search` on an open database, Chroma says it has the new value, but the search still uses the old one | The database must be opened again first. `ef_search_experiment` does that for every value. |
| The "best order" in nDCG only uses the 5 results we got | nDCG says if the 5 are in a good order. It does not say if better texts were missed. |
| The signs we clean are in one list, `chars`, at the top of `helpers.py` | `results` (for the texts) and `rr` (for the evidence) both use it, so both are always cleaned the same way. |
| 4 repeated texts are dropped, so the row position is not the same as the id | Use `dff.loc[id]`, not `dff.iloc[id]`. With `iloc`, more than half of the ids in the clean questions show the wrong text. |
| About 400 of the 3196 raw texts have broken letters. `Lumière` is stored as `LumiÃ¨re`. | The `evidence` is copied with the broken letters, so it still matches. |
| nDCG gave **1.0** to a failed search. For "Are many beetles territorial?", none of the 5 texts has the proof, but each shares 1 or 2 words with it, and they were in a perfect order. | Now a text with less than half of the evidence words counts as 0, so this question gets 0. |

---

## 7. Speed

This computer: Intel i7-1355U, **13.7 GB RAM**, no graphics card for AI.

| Model | Size | Fits in RAM? | One answer takes |
|---|---|---|---|
| llama3.2 | about 2 GB | Yes | about **2.5 seconds** (old prompt), about **0.8 seconds** (new prompt) |
| qwen3.8:27b | about 17 GB | **No**, it spills onto the disk | about **85 seconds**, even with thinking turned off |

Time to grade **all 408 yes/no questions** (5 results each):

| Setup | Calls | Time |
|---|---|---|
| llama3.2, 5 tries, old prompt | 10,200 | about **7 hours** |
| llama3.2, 5 tries, new prompt | 10,200 | about **2.5 hours** |
| qwen3.8:27b, 1 try | 2,040 | about **45 hours** |

The clean set has 467 yes/no questions, so each of these would take about 15% longer.

**We don't need this anymore.** With the `evidence` column and no AI, both scores for all 1,000 questions take about 40 seconds.

- With thinking on, qwen writes about 100 hidden words first. One answer then takes about **6 minutes**.
- The first qwen test was stopped after 3 questions because the computer ran out of memory. It was finished later, one question at a time (about 7 minutes per question).

---

## 8. Experiment 0: can the AI grader be trusted?

**This is history.** The search is not graded by an AI anymore, because of what we found here. We keep it, because we may need an AI grader for the written answers later.

Before we can compare ways to improve the pipeline, the **measuring tool** must be right.
The yes/no questions were graded by an AI model, so we first checked that model.

This test used the old public questions. It was done before the clean set was made.

### How we tested it

1. Pick **10 random yes/no questions** (random seed 7).
2. Get the 5 search results for each one: **50 texts**.
3. Claude read all 50 texts and marked each one:
   **1** = the text says the fact that answers the question. **0** = it does not.
4. Let the AI grader mark the same 50 texts.
5. Count how often the grader agrees with Claude.

All the setups below graded the **same 50 texts**.

### The two prompts

**Old prompt** (one long line):
> You are a serious and very useful SENTENCE grader… If the SENTENCE has enough information to answer the question correctly and precisely, return ONLY the NUMBER 1, otherwise return ONLY the NUMBER 0…

**New prompt** (this was in `yes_no_rr`, a function we don't have anymore):
```
You check if a passage answers a question.

QUESTION: ...
PASSAGE: ...

Rules:
- Reply 1 only if the PASSAGE itself says the fact needed to answer the QUESTION.
- Reply 0 if the PASSAGE is only about the same topic but does not say that fact.
- Reply 0 for picture captions, titles and book lists unless they say the fact.

Example: Is Paris the capital of France? / Paris is the capital and largest city of France. -> 1
Example: Is Paris the capital of France? / The Eiffel Tower at night. -> 0

Reply with only the number 1 or 0.
```

### Results

| Setup | Questions done | Agrees with Claude (Accuracy) | Said "good" (Predicted positive) | Really "good" (True positive) | Wrong "good" (False positive) | Missed good ones (False negative) | MRR it gives | Real MRR |
|---|---|---|---|---|---|---|---|---|
| llama3.2, old prompt, 5 tries | 10 of 10 | **22 of 50 (44%)** | 41 | 14 | **27** | 1 | 0.88 | 0.73 |
| llama3.2, new prompt, 5 tries | 10 of 10 | **44 of 50 (88%)** | 11 | 10 | 1 | **5** | 0.56 | 0.73 |
| qwen3.8:27b, old prompt, 1 try | 10 of 10 | **48 of 50 (96%)** | 13 | 13 | **0** | 2 | 0.68 | 0.73 |
| qwen3.8:27b, new prompt, 1 try | **0 of 10** (stopped before the first one was done) | – | – | – | – | – | – | – |

"Real MRR" is the MRR you get when you use Claude's marks.

### What each column means

Example numbers are from the first row (llama3.2, old prompt).

| Column | Type | What it means | Example |
|---|---|---|---|
| Setup | – | Which model and prompt did the grading, and how many tries per text | llama3.2, old prompt, 5 tries |
| Questions done | – | How many of the 10 questions finished. 10 questions = 50 texts. | 10 of 10 |
| Agrees with Claude | Accuracy | Texts where the grader and Claude gave the same mark (both 1 or both 0) | 22 of 50 |
| Said "good" | Predicted positive | Texts the grader gave a 1 | 41 |
| Really "good" | True positive | The grader said 1 **and** Claude said 1. A correct 1. | 14 |
| Wrong "good" | False positive | The grader said 1, but Claude said 0. The grader is too easy. | 27 |
| Missed good ones | False negative | Claude said 1, but the grader said 0. The grader is too strict. | 1 |
| MRR it gives | – | MRR on these questions using the grader's marks | 0.88 |
| Real MRR | – | MRR on the same questions using Claude's marks. This is the true score. | 0.73 |

How the numbers fit:

- Said "good" = True positive + False positive. (41 = 14 + 27)
- True positive + False negative = all the real good texts. (14 + 1 = 15)
- Agrees with Claude = True positive + both said 0 (True negative). (22 = 14 + 8)

How to read it:

- Many **false positives** = the grader is too easy, so "MRR it gives" is **too high**.
- Many **false negatives** = the grader is too strict, so "MRR it gives" is **too low**.
- A good grader has both near 0, and "MRR it gives" is close to "Real MRR".

### What this means, in simple words

- **Old prompt + llama3.2: too easy.** It says "good" to almost everything about the same topic. Picture captions like "Polar bear" got a 1. For "Are many beetles territorial?", no text talks about territory, and all 5 still got a 1. So the MRR looks **too high** (0.88 instead of 0.73).
- **New prompt + llama3.2: too strict.** It almost never says "good" by mistake (1 wrong out of 11). But it missed 5 real answers. For example:
  - "Egypt borders… the Gaza Strip and Israel to the east" got a **0**.
  - "wild kangaroos are shot for meat" got a **0**.
  So now the MRR looks **too low** (0.56 instead of 0.73).
- **Asking 5 times does not fix it.** Most texts get the same answer all 5 times (37 of 50 with the old prompt, 41 of 50 with the new one). The grader is not random. It is wrong in the same way every time.
- **qwen3.8:27b with the old prompt is the best so far: 48 of 50 right.** It never said "good" by mistake (0 false positives). It missed only 2 real answers:
  - Egypt, result 1 ("Egypt borders… the Gaza Strip and Israel to the east") got a **0**.
  - Polar bear, result 4 ("the bear's… habitat on the Arctic ice") got a **0**.
  So its MRR (0.68) is close to the real one (0.73), just a little low.
- A big model does not need the strict new prompt. The old prompt was only a problem for the small model.
- qwen was asked **once** per text, not 5 times, and still gave only clean "1" or "0" replies. But it is **far too slow** on this computer: about 85 seconds per text, so about 45 hours for all 408 yes/no questions.
- The new prompt also stopped the junk replies. The old prompt sometimes got "I'm ready to grade." instead of a number (3 of 250 times). The new prompt got 0 junk.

### Per question (1 = good, 0 = not good, for results 1 to 5)

| Question | Claude | llama old | llama new | qwen old |
|---|---|---|---|---|
| Is Indonesia a republic? | 1 1 0 0 0 | 1 1 0 1 1 | 1 1 0 0 0 | 1 1 0 0 0 |
| Is Egypt bordered by the Gaza Strip? | 1 1 0 0 0 | 1 1 1 0 0 | 0 0 0 0 0 | 0 1 0 0 0 |
| Are wild kangaroos shot for meat? | 1 0 0 0 0 | 1 1 1 1 1 | 0 0 0 0 0 | 1 0 0 0 0 |
| Is Romania a country in southeastern Europe? | 1 0 1 0 0 | 1 1 1 1 1 | 1 0 1 0 0 | 1 0 1 0 0 |
| Was Anders Celsius a Swedish astronomer? | 1 1 0 0 0 | 0 1 0 1 1 | 1 0 0 0 0 | 1 1 0 0 0 |
| Are many beetles territorial? | 0 0 0 0 0 | 1 1 1 1 1 | 0 0 0 0 0 | 0 0 0 0 0 |
| Are otters playful animals? | 1 0 0 1 0 | 1 1 0 1 1 | 1 0 0 1 0 | 1 0 0 1 0 |
| Was Calvin Coolidge Republican? | 0 0 0 0 0 | 0 0 1 1 1 | 0 0 0 1 0 | 0 0 0 0 0 |
| Did John Adams represent the Continental Congress in Europe? | 1 0 0 1 0 | 1 1 1 1 0 | 1 0 0 1 0 | 1 0 0 1 0 |
| Does a polar bear live in the Arctic? | 0 0 1 1 0 | 1 1 1 1 1 | 0 0 1 0 0 | 0 0 1 0 0 |

### Be careful with these numbers

- Only 10 questions (50 texts). A bigger test could give different numbers.
- The "right answers" are Claude's marks, not a person's. A few were hard to call:
  - An Indonesia text says "Indonesian Republic" only in passing.
  - The Coolidge life story never says the word "Republican".
  - One otter text is about the river otter only.
- The new prompt was written **after** looking at these same 10 questions. The caption rule came from mistakes seen here. So the new prompt may look a bit better on these 10 than it would on new questions.

---

## 9. What to do next

### First: finish the baseline

The search part is done (part 5). What is left:

1. **Build answer writing** (the G): a model writes the answer from the 5 texts.
2. **Pick a way to score answers**, then score the baseline answers.

If we need an AI grader for the answers:

- Make the new prompt less strict. For example: "Reply 1 if the passage says the fact, even if it also talks about other things."
- Test it on new questions (another random seed), so the prompt is not tuned to the same 10.
- Try a medium model that fits in RAM, with the old prompt. qwen3.8:27b is right (48 of 50) but far too slow here.

### Then: ways to improve it

| Idea | What changes | Part it should help | Status |
|---|---|---|---|
| Higher `ef_search` | Chroma looks at more texts before it picks the top 5 | Retrieval | **Done, experiment 1** (below). The scores stayed the same. |
| Chunking | Cut long texts into small pieces (`config.py` already has size 200, overlap 50) | Retrieval | Not tried yet. A rough side test gave MRR 0.775, lower than the baseline (0.808 for all 1,000 questions). |
| Better embedding model | Use a stronger model than `all-MiniLM-L6-v2` | Retrieval | Not tried yet |
| Reranking | Get more results (like 20), then let a second model put the best 5 on top | Retrieval | Not tried yet |
| Hybrid search | Mix word matching (like BM25) with the number search | Retrieval | Not tried yet |
| Query rewriting | Let a model rewrite the question before searching | Retrieval | Not tried yet |
| More or fewer results | Change top 5 to top 3 or top 10 | Retrieval and answers | Not tried yet |
| Better answer prompt | Change how the answer model is asked | Answer quality | Not tried yet |

### Experiment 1: a higher `ef_search`

**What is `ef_search`?** Chroma does not compare the question with all 3,196 texts. It links each text to up to 16 of its closest neighbours. A search starts at one text, moves to the neighbours that are closest to the question, and keeps a list of the best ones. **`ef_search` is how long that list can be.** With a longer list it looks at more texts, so it misses less, but it is a bit slower. You still get 5 results.

**How we test it:**

- The values are 100 (the default), 200, 400, 800, 1600 and 3196 (the whole corpus).
- Only `ef_search` changes. The questions, the scores and the database stay the same.
- The database is **not built again** for each value, because a new build moves the scores a tiny bit by itself (part 6).
- The database is **opened again** for each value. If not, Chroma keeps using the old one (part 6).

**Results** (22 December 2026):

| `ef_search` | MRR | nDCG | Top 5s that are not the same as in a full search | One search takes |
|---|---|---|---|---|
| 100 (baseline) | 0.808 | 0.833 | 0 to 2 of 1,000 | 0.0022 seconds |
| 200 | 0.808 | 0.833 | 0 to 1 of 1,000 | 0.0023 seconds |
| 400 | 0.808 | 0.833 | 0 | 0.0026 seconds |
| 800 | 0.808 | 0.833 | 0 | 0.0031 seconds |
| 1600 | 0.808 | 0.833 | 0 | 0.0037 seconds |
| 3196 (whole corpus) | 0.808 | 0.833 | 0 | 0.0041 seconds |

A "full search" checks every text and skips nothing. For that column, the database was built 10 times and every value was tried on each one.

**What it means:**

- **A higher `ef_search` does not raise the scores here.** All 6 rows are the same.
- With 100, Chroma already finds almost the same top 5 as a full search. So there is nothing left to win with this setting.
- The scores are not held back by texts that Chroma skips. They are held back by which texts the embedding model thinks are close to the question. So a better embedding model or reranking has a better chance to help.
- A higher value does make the scores **steady**. With 100, a new build can move MRR a little (from 0.8075 to 0.8081 in our tests). From 400 up, it was 0.8078 every time.
- **The setting really works.** With 5, MRR drops to 0.77 or 0.78.
- **Do this test again after chunking.** With 200-character chunks there are 9,178 pieces to search and not 3,196, so more can be missed.

### How to log each experiment

| Experiment | What changed | MRR | nDCG | Answer score | Better than baseline? |
|---|---|---|---|---|---|
| Old baseline (public questions) | nothing | 0.64 | 0.71 | – | Don't compare, other questions |
| **Baseline** (all 1,000 clean questions) | nothing | 0.808 | 0.833 | – | – |
| **1. `ef_search` 200 to 3196** | `ef_search` | 0.808 | 0.833 | – | No, the same |
| (next one) | | | | | |

---

## 10. Little lessons relearned along the way

| Lesson | What happened |
|---|---|
| **Don't trust data just because it is on a platform.** | Our questions came from Hugging Face, so we trusted them. When we read them, 17 answers were wrong and some questions were junk. Read the data yourself first. |
| **A wrong answer key gives a wrong score.** | This is why we rewrote the questions (part 3). With wrong answers, a better pipeline can even look worse. |
| **Count your rows before you trust a score.** | One test script had 566 fact questions instead of 510, because a "." was not removed. It gave 0.58 instead of 0.64. |
| **Small tests can fool you.** | The yes/no MRR of 0.73 came from only 10 questions. The real number could be anywhere from about 0.46 to 1.0. |
| **An AI can be sure and still be wrong.** | llama3.2 gave the same answer 5 times for most texts, and still got 28 of 50 wrong with the old prompt. |
| **Test your score on a search that failed.** | nDCG gave 1.0 to a question where none of the 5 texts had the answer. A bad search must get a bad score. |
| **Check that a setting is really used.** | We set `ef_search` to 5 and to 3,196 and got the same results. The number was saved, but the open database still used the old one. Without this check, we would have said that `ef_search` does nothing. |
| **A row position is not an id.** | After 4 repeated texts are dropped, `dff.iloc[2387]` is not text 2387. `dff.loc[2387]` is. |
| **The writer should not be the only checker.** | Claude wrote the clean questions and checked them. So a person checked 20 random ones too. |

The questions were rewritten by Claude (model `claude-opus-5-6`, effort level max). Part 3 has the details.

---

## 11. Diagram

There is a picture of the whole system (made on 20 Dec 2026, before the functions moved to `helpers.py`):
`.archify/architecture-rag-repo-20261220-221127/rag-repo.html` (open it in a browser).
