# Assignment 1: Name That LLM — data and validation design

Notes for future sessions working on `Assignment1.ipynb`. Brief: `Name_That_LLM_assignment.md` (section 6.1 covers validation).

## The data

| Source | Rows | Structure | Used for |
|---|---|---|---|
| Competition `train.csv` | 2,699 | 150 prompts × 18 models (one prompt lacks one model), columns `id, prompt_id, text, model` | training and **all** validation |
| Competition `test.csv` | 3 (download) | The real ~4,000 test passages are hidden; Kaggle reruns the notebook on them. They are unseen prompts with an unequal class mix | only at submission |
| Open pool `crtproduction/name-that-llm-open-pool` (v24) | 478,404 | 84 source datasets, 7 licences, same 18 labels, 34 columns | **training only** |

## Step by step: how the data is split (notebook sections 2 and 2b)

### Step 1 (section 2): the validation split, competition data only
1. Split by **prompt, never by row**: `GroupShuffleSplit(test_size=30, random_state=42)` with `prompt_id` as the group.
2. 30 prompts go to `val_df` with **all 18 answers each** (~540 passages), and 120 prompts go to training (~2,160 passages).
3. An assert checks that no `prompt_id` is on both sides and that all 18 models appear on both sides.
4. `val_df` never contains pool rows. Only competition passages are guaranteed to look like the hidden test set, so this is the only honest estimate.

### Step 2 (section 2b): the open pool, added to training only
1. **Remove leakage.** Drop pool rows flagged `flag_near_train_prompt` or `flag_train_prompt_regen` (near, or regenerated from, a competition train prompt, which includes the validation prompts), plus any exact text match with `train.csv`. `train.csv` has no prompt text, so this step relies on the dataset author's flags.
2. **Keep the competition's structure.** Keep only prompts (`prompt_canon`) that **all 18 models** answered: 933 prompts. Every model then sees the same topics, so the classifier has to learn style, not topic.
3. **One passage per (prompt, model):** the one with the highest combined weight `w` (see below). The result is 933 × 18 ≈ 16.8k rows, perfectly balanced.
4. **Each pool prompt is its own group:** `prompt_id = "pool:" + prompt_canon`. A future `GroupKFold` then keeps all 18 answers of a prompt together, and an assert checks that pool and validation prompt IDs don't overlap.

**Rule for any future change:** a prompt and all of its 18 answers always go on the same side of every split (train / validation / CV fold). Never split by row.

## The open pool weights (from the dataset README)
- `w = match_weight × w_both × src_w × panel_w`. **Sample or select by `w`**, as the author recommends.
  - `match_weight`: iterative proportional fitting on typography and length, per label. It averages 1.0 for each model, ranges from 0.02 to 50, and 99% of values are below 3.9. Only 12 rows are ≥ 40.
  - `w_both`: adversarial "host-likeness", i.e. how much a passage looks like real competition text.
  - `src_w`: source correction (one source is 21.5% of the pool).
  - `panel_w`: most likely related to `panel_labels`, the number of models that answered the same prompt.
- The author's full recipe is 8,000 per label, and 16,000 for the weak labels glm-5.3, glm-5.3-flash, claude-fable-5, gemini-3.7-flash and kimi-k3. That is ~150k rows, too slow on Colab, so the notebook uses the 933 complete prompts instead.
- The weights are heuristics, validated only with TF-IDF and a 0.6B reader. Proxy-generated rows are flagged in `flag_kb_proxy`.

## Findings worth knowing
- Pool quality: 0 empty texts, 0 duplicate texts, 0 texts with conflicting labels, and the same 18 label names as the competition.
- **Sampling per model independently breaks the prompt structure.** With 500 per model, 87% of sampled prompts appeared for only one model (a topic shortcut), and 2,882 rows repeated a prompt that model already had. Hence the 18-model prompt design.
- Class sizes in the full pool are uneven: 38.8k (gpt-5.6-luna) down to 5.8k (qwen3.8-max).
- The pool has `gen_reasoning` (11 values) and `gen_served_model` (49) columns. They are the place to check which reasoning effort or model variant best matches the competition. Not analysed yet.
- Selected pool passages (top `w` per prompt and model) vs. the whole pool, medians: `w` 0.69 vs 0.46, `match_weight` 1.06 vs 1.00, but `w_both` 0.47 vs 0.62. 10% of the selected rows have `w` < 0.12, and the proxy share rises from 20% to 27%. The Claude models get the lowest-`w` passages. Possible refinements: drop prompts with a very low-`w` passage, exclude `flag_kb_proxy` rows, rank by `match_weight × w_both`.

## Results: competition + open pool (933 prompts × 18), Colab L4
Validation: the same 30 held-out competition prompts (540 passages) as all earlier runs.

| Model | Recipe | Balanced acc. | Macro F1 | 95% CI (bal. acc.) | Train time |
|---|---|---|---|---|---|
| TF-IDF + LR | char 2–4-grams | 0.394 | 0.393 | [0.356, 0.433] | – |
| ModernBERT-large (v3-openpool) | 5 ep, lr 2e-5, batch 8, best epoch 5 | 0.478 | 0.477 | [0.436, 0.518] | 49 min |
| UltraBERT-380M (v2-openpool) | 3 ep, lr 1e-5, batch 4 × accum 4, best epoch 3 | **0.489** | **0.493** | [0.449, 0.529] | 32 min |
| Ensemble (equal-weight probabilities) | – | **0.522** | 0.520 | [0.480, 0.562] | – |

- The pool clearly helps: both encoders are ~9–12 points above the brief's 0.37–0.40 for competition-only encoders. An earlier interrupted run (500 per model sampled by `match_weight`) reached 0.435 at ModernBERT epoch 2.
- ModernBERT vs UltraBERT: −0.010, 95% CI [−0.054, +0.033], a tie. UltraBERT is better at the provider level (0.80 vs 0.76).
- The ensemble beats ModernBERT (+0.044, CI [+0.023, +0.067]) and probably UltraBERT (+0.034, P = 0.96). The two encoders agree on only 58% of passages.
- ModernBERT overfits after epoch 2 (val loss 1.60 → 3.15, while accuracy creeps up within noise), so 3 epochs is enough. UltraBERT's validation loss stayed at 1.43–1.56.
- Weakest labels: glm-5.3 (F1 0.15–0.38), kimi-k3 (0.23–0.29), claude-opus-4-8 (0.29–0.37). The biggest cross-provider confusion is GLM ↔ Claude.

## Hugging Face repos (never overwrite older versions)
| Model | Version | Training data |
|---|---|---|
| `name-that-llm-modernbert-large-v2` | v2 | competition only |
| `name-that-llm-ultrabert-380m` | v1 | competition only |
| `name-that-llm-modernbert-large-v3-openpool` | v3 | competition + open pool (933 prompts × 18) |
| `name-that-llm-ultrabert-380m-v2-openpool` | v2 | competition + open pool (933 prompts × 18) |

New experiments get a new repo name with the next version number and a suffix for the data used.

## Practical notes
- Run on Colab with an L4 (bf16). The brief's reference times for competition-only data are ~13 min for ModernBERT-large and ~6 min for UltraBERT per 5-epoch run. With ~19k rows it took 49 min (ModernBERT, 5 epochs) and 32 min (UltraBERT, 3 epochs). Time grows linearly with the number of rows.
- With gradient accumulation, the Trainer's logged training loss is summed over the accumulation steps (about 4× too high for UltraBERT). It is a display quirk only.
- `OpenPool_explore.ipynb` holds the quick checks on the pool: structure, leakage, lengths, weights and samples.
- The local `~/.kaggle/kaggle.json` belongs to an account that has not joined the competition, so the competition files only download in Colab, which uses the token from the Drive `.env`.

## Experiment log
| Branch | Idea | HF repos | Notes |
|---|---|---|---|
| `exp/far-prompts-350` | Section 2c adds 350 unused complete pool prompts with the lowest mean `w_both` (least competition-like) on top of 2b. Same 30 validation prompts. | `name-that-llm-modernbert-large-v4-far350`, `name-that-llm-ultrabert-380m-v3-far350` | Not run yet. Baseline (exp-001) to beat: ModernBERT 0.478, UltraBERT 0.489, ensemble 0.522 balanced accuracy. Needs at least 350 unused complete prompts; the cell asserts otherwise. |

### Running an experiment (no manual git)
1. `python exp.py start "one-line hypothesis" --parent exp-001` commits the notebook on the current experiment branch and tags it `exp-NNN`.
2. Run the notebook in Colab. Its last cell writes `experiments/<EXP_ID>/run.json` to Drive.
3. `python exp.py finish exp-NNN "<path to run.json>" --verdict kept|rejected|revisit` adds the run to `experiments/experiments.csv` and commits it **on `main`**, whichever branch is checked out.
4. `python exp.py list` shows the log; `python exp.py rerun exp-NNN` checks out that experiment's exact code.
