# Assignment 1: Name That LLM

**Fine-tuning encoder models for LLM authorship attribution**

Course: Generative AI with LLMs | Instructor: Jesper Wulff | Kaggle competition: [Name That LLM](https://www.kaggle.com/competitions/name-that-llm)

---

## Practical details

This is the first of four assignments in the course. You are welcome to work on the assignments together, and I encourage it, but what you hand in must be your own individual work: your own text, your own notebooks, your own submission. When the course is over you hand in one combined PDF with your answers to all assignments, followed by an appendix that contains your Jupyter notebooks for each assignment.

**Deadline for the combined PDF: 11 January 2027 at 12:00.**

**Length.** The full take-home assignment (all assignments together) must not exceed 18,000 characters including blanks. Graphs and tables count 800 characters each regardless of their size. Appendices and a front page do not count. Budget your characters across the four assignments as you see fit; this one needs about a quarter of them, roughly 4,500 characters, tables and figures included.

For this assignment the PDF must contain: (1) your report, (2) in the appendix, your executed notebook(s) and the evidence of your Kaggle submission described in section 5.

---

## 1. Why this assignment

Every passage in this competition is a short answer (40 to 250 words) written by one of 18 frontier language models from OpenAI, Google, Anthropic, Alibaba (Qwen), Z.AI and Moonshot AI. Given only the text, you must predict which model wrote it. Telling the models apart matters in practice: it is how you audit whether an API serves the model you pay for, how you trace the provenance of generated text, and how you study the stylistic fingerprints that post-training leaves behind. It is also a hard 18-way problem, because sibling models from the same provider write in nearly the same register.

You will fine-tune two recent encoder architectures on the competition data, compare them with a protocol that respects how the test set was built, analyse where and why they fail, and ship your best model to the live Kaggle leaderboard.

## 2. The data and the competition

- **Training data.** `train.csv` has 2,699 passages with columns `id`, `prompt_id`, `text`, `model`. There are 150 prompts and every prompt was answered once by each of the 18 models (one prompt lacks one model). The dataset is therefore balanced by construction.
- **Test data.** About 4,000 hidden passages written for prompts that do not occur in the training data, with an unequal number of passages per model and no `prompt_id` column. The public leaderboard is computed on roughly 40% of them; the final ranking uses the other 60%.
- **Metric.** Balanced accuracy, i.e. the mean over the 18 models of the per-class recall. Chance level is 1/18 = 0.056. Because the test class mix is unequal, plain accuracy and balanced accuracy can disagree.
- **Format.** This is a code competition: your Kaggle notebook is re-run by Kaggle with internet switched off and must write `submission.parquet` with the columns `id` and `model` (one of the 18 exact model names).
- **Rules.** Join the competition and read its rules page before you start. Publicly available external data is allowed under the rules current at the time of writing; you are responsible for checking the rules you accept and for licences of anything you use.

## 3. Tasks

### 3.1 Task 1: fine-tune ModernBERT

Fine-tune `answerdotai/ModernBERT-large` as an 18-way sequence classifier with the Trainer API (or an equivalent training loop). Use a validation split that keeps whole prompts out of training (section 6.1). Report balanced accuracy, macro F1 and accuracy on the validation prompts, and show the learning curves per epoch.

### 3.2 Task 2: fine-tune UltraBERT

Repeat the exercise with `dmis-lab/UltraBERT-380M`, using the same split, the same metrics and as far as possible the same recipe, so that the two models are comparable. Document every change the model forced on you (tokenizer special tokens, library versions, learning rate) and why you made it.

### 3.3 Task 3: error analysis comparing the two models

This is the core of the assignment. Numbers alone do not count as analysis; I want to know what the models learn and where they break. At a minimum:

- A results table with both encoders and a cheap reference point (for example character n-gram TF-IDF with logistic regression) on the same validation prompts.
- Per-class F1 and confusion matrices.
- For each model, sort the validation passages by their per-passage loss and read the top and the bottom of the list (the approach of Tunstall, von Werra and Wolf in *Natural Language Processing with Transformers*). What do the hardest passages have in common: label problems, formatting quirks, length, style-forcing prompts, sibling models? Show examples.
- Where do the two models disagree, which one is right, and do they fail on the same passages?
- Is the difference between the two models real? Use a paired bootstrap over the validation passages, or several training seeds, and compare the gap with the run-to-run variation before you call a winner.
- A short, argued conclusion: which model do you submit, and what would you change next?

### 3.4 Task 4: submit your best model to Kaggle

Package the model you chose, run it in a Kaggle notebook with internet disabled, submit the resulting notebook version to the competition and report your public leaderboard score together with your validation estimate. Section 7 walks you through the mechanics; section 5 says what evidence I need.

*Optional stretch:* try to push the score with anything the rules allow (external data in the right register, ensembling, test-time tricks) and report what helped on your validation split, not only on the leaderboard.

## 4. Deliverables

Your answer to this assignment is one part of the combined PDF you hand in at the end of the course. For this assignment it consists of:

1. **Report** (counts towards the 18,000-character limit of the combined assignment): validation design and why; results table; the error analysis with concrete examples; what you submitted, the public score, and how it compares with your validation estimate.
2. **Appendix: notebook(s)** (executed, with outputs) that run top to bottom and reproduce every number in your report: data loading, split, both fine-tuning runs, the error analysis, and the offline inference notebook you ran on Kaggle.
3. **Appendix: Kaggle evidence** as specified in section 5.

## 5. Showing that you submitted: how I verify

The hand-in is graded anonymously, so nothing on Kaggle may reveal who you are: not your team name, not your Kaggle username or display name. The leaderboard is public and searchable, and I verify your submission by searching the leaderboard for the team name you state in your report. Two steps:

**Step 1: generate a code and use it as your team name.** Before your first submission, generate six random lowercase letters or digits, for example with

```bash
python -c "import secrets; print('GAI26-' + secrets.token_hex(3))"   # e.g. GAI26-a3f9c2
```

Do not derive the code from your name, student number, birthday or anything else that identifies you. Set your Kaggle team name (Competition page, Team tab) to exactly that code, `GAI26-` prefix included, and keep it unchanged until grades are released.

**Step 2: make your Kaggle profile pseudonymous.** The leaderboard links each team to its members' profiles, so your Kaggle display name and username (the part of your profile URL) must not contain your real name or anything else that identifies you. Change them in your Kaggle account settings, or use a fresh Kaggle account for this course. Keep your notebook and dataset private.

Then, in your report, state the code on the first page of your answer to this assignment and put two things in the appendix: a screenshot of the **My Submissions** tab showing the notebook version, public score and submission date of the entry you count as your best, and the executed Kaggle notebook itself (section 4). You do not need to share anything with me; if two reports claim the same code, or the notebook in an appendix does not match the leaderboard entry, I will ask the authors to share the notebook with my Kaggle account to demonstrate ownership. So do not reuse or borrow a code.

A submission counts only if the notebook version ran successfully on Kaggle and was submitted to the competition; a notebook that merely produced a file does not appear on the leaderboard.

## 6. Tips and gotchas

I did this assignment myself before giving it to you. The points below cost me the most time. They are not a recipe, and your mileage may vary, but they will save you an evening or two.

### 6.1 Validation

- **Split by prompt, never by row.** The test prompts are unseen, so hold out whole prompts (`GroupShuffleSplit` or `GroupKFold` with `prompt_id` as the group). A random row split lets the model recognise the prompt instead of the author and reports scores you will never see on the leaderboard.
- **Expect noise.** Thirty held-out prompts are 540 passages; a bootstrap interval on balanced accuracy is about ±0.04. Differences smaller than that are not evidence.
- **Calibration points.** A character TF-IDF + logistic regression baseline scores about 0.32 on a grouped split and 0.35 on the public leaderboard. Encoders fine-tuned on the competition data alone land around 0.37 to 0.40 on both. The public leaderboard top was 0.69 in October 2026 and a widely copied public notebook sat at 0.61, so there is a lot of headroom; most of it comes from more (and matching) data, not from a bigger model.

### 6.2 Fine-tuning

- **Precision.** Use bf16 on an Ampere or newer GPU (L4, A100). On a T4 stay in fp32; fp16 is unstable for ModernBERT. On an L4 one 5-epoch run takes about 6 minutes for UltraBERT and 13 minutes for ModernBERT-large.
- **Library versions.** UltraBERT is supported natively from transformers 5.20; older releases need `trust_remote_code=True`. In the 5.x series several `TrainingArguments` changed: `warmup_ratio` is gone (pass a fraction to `warmup_steps`), `group_by_length` is gone, and `Trainer(tokenizer=...)` became `processing_class=...`.
- UltraBERT's tokenizer uses id 0 as pad, bos and eos; set `model.config.pad_token_id` yourself and do not pass `token_type_ids`.
- **Check that the best checkpoint really came back.** `load_best_model_at_end` can fail silently when the saved weight names differ from the in-memory ones (it did for UltraBERT: only the classification head was restored). After training, reload the best checkpoint with `from_pretrained` and verify that its validation score equals the best epoch's.
- **Colab forgets.** The disk is wiped when the runtime disconnects. Save the best checkpoint (`save_pretrained`) and copy it to Drive or upload it to Kaggle as soon as training ends, and keep the browser tab open while a long run matters.

### 6.3 Compute

Colab Pro with an L4 is comfortable; a free T4 works with fp32, fewer epochs and patience. Kaggle's own notebooks offer a T4 or P100 with a weekly quota, which is enough for inference and for a modest fine-tuning run. Store secrets (Kaggle API token, Hugging Face token) in Colab's Secrets panel, never in the notebook.

## 7. Submitting to Kaggle: a walk-through

1. Save your fine-tuned model with `save_pretrained` (model and tokenizer; about 1.5 GB for either encoder) and upload the folder as a private Kaggle dataset (the Kaggle API or `kagglehub.dataset_upload` works from Colab). Wait a few minutes: Kaggle processes a new dataset version before notebooks can see it.
2. Create a Kaggle notebook from the competition page, add the competition data and your dataset as inputs, and switch Internet off in the notebook settings. The notebook must load the model from `/kaggle/input/...`, read `/kaggle/input/competitions/name-that-llm/test.csv` and write `submission.parquet` to the working directory.
3. Save & Run All, wait for the version to finish, then press **Submit to Competition** on that version. Kaggle re-runs the notebook on the hidden test set and the score appears under My Submissions and on the leaderboard. Daily submission limits apply.

**Things that bit me:**

- **Kaggle's library versions lag.** At the time of writing Kaggle's image had transformers 5.16, which cannot load UltraBERT natively. Either submit ModernBERT, or ship the model's custom modelling code inside your dataset folder and load with `trust_remote_code=True`, or attach a wheel as a dataset and install it offline. Check `transformers.__version__` at the top of the notebook.
- **Loading from the dataset mount is slow.** Reading 1.5 GB of safetensors straight from `/kaggle/input` took 10 to 30 minutes in my runs because the file is memory-mapped over a network file system. Copy the model folder to `/tmp` first; the copy takes about 20 seconds and the load a few more.
- **Make the notebook fail loudly.** Assert that the loaded model has no missing weights (`output_loading_info=True`), that the submission has exactly the test ids with no duplicates or nulls, and that every label is one of the 18 names. A silent partial load submits noise.
- **Prove which weights ran.** Print the accuracy on a few hundred labelled passages from `train.csv` in the notebook log. A model that never saw them should be far above chance; one trained on them should be near 1.0. This also catches the case where Kaggle attached an older version of your dataset.
- **Timing.** Inference itself is fast: a few hundred passages per second on a T4. If your notebook takes more than a few minutes, the time is going into loading, not predicting.

## 8. Checklist before you hand in

- [ ] Notebook(s) run top to bottom and reproduce the report's numbers.
- [ ] Both encoders were evaluated on the same prompt-grouped validation split with the same metrics.
- [ ] The error analysis contains concrete passages, not only tables.
- [ ] Your Kaggle team name is `GAI26-` followed by your random six-character code, the same code is stated on the first page of your answer, and the My Submissions screenshot is in the appendix.
- [ ] Your Kaggle display name and username contain nothing that identifies you.
