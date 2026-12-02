# Final held-out evaluation on `test.json`: pre-registered protocol

**Status: run once on 2026-11-18; results in section 12.** This page fixes every choice of the one sealed evaluation of the
frozen model on the 102 CUAD test contracts before the test file is opened. The team authorised
exactly one such evaluation. Nothing on this page may change after the preflight starts, except
the Results section (section 12), which the run fills in, and dated amendments (section 11).

Script: `scripts/evaluate_final_test.py`, helpers in `clausetriage/holdout_metrics.py`, `clausetriage/holdout_report.py`
and `clausetriage/sealed_run.py`. Tests: `tests/test_evaluate_final_test.py`, `test_holdout_metrics.py`,
`test_holdout_report.py`, `test_sealed_run.py` (none of them read `test.json`).

## 1. Question and what is primary

**Primary question:** how well does the released model detect the 41 CUAD categories in contracts
it has never seen? The answer is the **chunk-level detection quality of the frozen bundle at its
own thresholds**, reported as per-category precision, recall, F1 and AUPR, and as macro-F1 and
macro-AUPR, each with a contract-bootstrap 95% interval. Macro-F1 is the headline, with macro-AUPR
next to it. Accuracy is never reported.

Everything in section 6 is **secondary**. It is descriptive, gets no verdict, and never replaces
the primary result.

## 2. Frozen configuration

| Item | Frozen value |
|---|---|
| Test data | `data/cuad/test.json`, git blob `16cb5c6aa4733bcaf46e24a1ee868b47a6731461` (unchanged since the initial commit `d0a04de`, 2026-08-20); 102 contracts expected. Its SHA-256 is computed by the preflight and must be identical at the run. |
| Model | `models/word_char_tfidf.joblib`, release `model-word-char-tfidf-v1`, SHA-256 `6fd84c28600fcac844b488c1c404aa56fed7de9daab007589c9b42a34f0bd194` (`BUNDLE_SHA256` in `clausetriage/registry/demo_model.py`). Word (1-2 gram) + char_wb (3-5 gram) TF-IDF, one-vs-rest logistic regression, C = 1.0, balanced class weights. |
| Training data of the model | The 260 training contracts of `split_by_contract(train_separate_questions.json, 0.2, seed 42)` then `(0.2, seed 42)`; contract-ID digests `44e5d6e9...` (training), `271e0681...` (calibration), `495488d5...` (evaluation). Training file SHA-256 `7de21d2b...dab4`. |
| Thresholds | The bundle's own 41 thresholds, equal to `results/word_char_tfidf_nested/word_char_tfidf_thresholds.json`, F1-optimal on the 66 calibration contracts. Unchanged. A chunk is detected when probability >= threshold (float64), as `ClauseModelBundle.predict` does. |
| Chunker | `chunk_sentence_windows`, 512 tokens, 64 overlap, tokenizer `distilbert/distilroberta-base` revision `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b`, loaded only from `.venv/hf-cache` (`local_files_only`). |
| Labels | `load_cuad` (category = question id after the last `__`, trailing `_N` removed); a chunk is positive for a category when any answer span of that category shares at least one character with it (`spans_overlap`). Spans that straddle chunks label every chunk they touch. |
| Category order | `CATEGORIES` (41, alphabetical). |
| Risk weights | `v2-team-proposed`, content SHA-256 `8d8e8e26...0995` (`clausetriage/risk/weights/default_weights_v2.json`). |
| Pinned inputs | Line-ending-normalised SHA-256 of both threshold files, the weight file and `category_descriptions.csv` (`PINNED_FILES`); any difference stops the run before the data is read. |
| Bootstrap | 10,000 replicates; each draws 102 contracts with replacement, `numpy.random.default_rng(20261147).integers(0, n, size=n)` (the project rule 20261105 + split seed 42); every statistic uses the same draws. The registered interval is the **BCa 95% interval** (bias correction from the share of replicates below the estimate, acceleration from a leave-one-contract-out jackknife); plain 2.5th/97.5th percentile bounds are stored alongside. Where BCa is undefined (for example, every replicate on one side of the estimate) the percentile interval is used and marked. |
| Libraries | As pinned in `requirements*.txt` (numpy 2.5.1, scikit-learn 1.9.0, scipy 1.18.0, pandas 3.0.6, joblib 1.6.0, transformers 4.57.6, tokenizers 0.22.2); the run records the installed versions. |

The run also checks, before reading the data, that the bundle reproduces the saved seed-42
calibration probabilities within 1e-5 and that the bundle's thresholds and config match the table.

## 3. Metric definitions

- **Per category:** support (positive chunks), TP/FP/FN, precision, recall and F1 at the frozen
  threshold (0 when undefined, as `zero_division=0`), and AUPR (`average_precision_score`, undefined
  when the category has no positive chunk).
- **Macro-F1:** mean F1 over all 41 categories. A category with no test positives contributes 0
  (the project's fixed-41 convention).
- **Macro-AUPR:** mean AUPR over categories with at least one test positive.
- **Intervals:** contract-bootstrap BCa intervals as in section 2, with thresholds fixed. Point
  estimates are always computed on the full test set, never taken from the bootstrap. In a
  replicate, macro-AUPR averages the categories that have positives in that replicate; per-category
  AUPR intervals use the replicates where the category is defined (the count is reported).
- **Why BCa, not the percentile interval:** the development dry run (section 9) showed that the
  bootstrap distribution of macro-AUPR sits about 0.019 above the point estimate. Rare, low-AUPR
  categories drop out of 55% of replicates, and AP rises when contracts are duplicated. Macro-F1 sits
  about 0.006 below it. On the dry run, the percentile interval for macro-AUPR, [0.578, 0.658] around
  0.597, would have read "higher than development", although the five-seed mean 0.563 is plausible.
  BCa corrects for that shift. The project's earlier intervals were percentile intervals on paired
  *differences*, where the shift largely cancels; their percentile bounds are still reported here
  for comparison. This choice was made on development data, before `test.json` was opened.
- Also reported, descriptively: macro-F1 over categories with positives.

## 4. Low-support categories

- **Unscorable:** no test positives. Shown with AUPR "n/a", counted as F1 0 in macro-F1, excluded
  from macro-AUPR, listed by name. Nothing is said about how the model does on them.
- **Insufficient support:** 1-9 test positives. Metrics and intervals are shown, but no
  per-category claim is made about them.
- **Reported:** 10 or more test positives.
- **Buckets** (common 30+, uncommon 10-29, rare <10) are defined by mean development support over
  the five seeds, so membership is fixed now (19 / 13 / 9 categories, as in
  `results/error_analysis/category_summary.csv`). The bucket table compares mean test F1/AUPR
  with the development means of the same categories.

## 5. Reading the primary result (fixed now)

**Development reference** (recomputed from the saved runs `results/word_char_tfidf_nested[_seed*]`,
each seed with its own calibration thresholds, and pinned in the tests):

| | Five-seed mean | Range of the 5 seeds | Seed 42 (the released model's split) |
|---|---:|---:|---:|
| Macro-F1 | 0.5040 | 0.4727-0.5331 | 0.5331 |
| Macro-AUPR | 0.5633 | 0.5312-0.5971 | 0.5971 |
| Word-only macro-F1 | 0.4319 | 0.3963-0.4760 | 0.4760 |

The five-seed mean is the reference. Seed 42 was the best of the five splits, so quoting 0.533 as
"the development number" would overstate it. (`CLAUDE.md` quotes 0.505, which comes from the
reranker analysis, where seeds 17 and 101 used re-fitted thresholds. The nested runs' own value is
0.504.)

For each of macro-F1 and macro-AUPR, with test value T and interval [L, U], the reference is the
**range of the five development splits** [min, max] (macro-F1 0.4727-0.5331, macro-AUPR
0.5312-0.5971; amended 2026-11-18, see section 11). The script assigns the reading mechanically
(`compare_with_reference`) and the report uses the matching sentence. The sentences below are for
macro-F1; macro-AUPR uses the same wording with its own mean and range.

| Condition | Reading | Sentence |
|---|---|---|
| [L, U] overlaps [min, max] (L <= max and U >= min) | consistent | "On the 102 test contracts, macro-F1 was T (95% CI L-U), consistent with development: the five development splits ranged from 0.473 to 0.533 (mean 0.504; difference T - 0.504)." |
| U < min | lower | "On the 102 test contracts, macro-F1 was T (95% CI L-U), lower than development: the whole interval lies below the five development splits (0.473-0.533, mean 0.504), so the development splits overestimated performance on new contracts by about 0.504 - T." |
| L > max | higher | "On the 102 test contracts, macro-F1 was T (95% CI L-U), higher than development: the whole interval lies above the five development splits (0.473-0.533, mean 0.504; difference T - 0.504), so the development splits were conservative." |

Under a "consistent" reading, add "the point estimate is below every development split" (T < 0.4727)
or "... above every development split" (T > 0.5331) when that applies. Explanations for a gap (for example, different contract types in
the test set) may only be offered as hypotheses, labelled as such, and are never tested on the
test set.

**Per category:** a category with "reported" support is called worse (better) on test only when
its five-seed development mean F1 is above (below) its test 95% interval. The number of such
categories is reported. With 41 intervals, about two will fall outside by chance, so a single
category is not over-interpreted.

## 6. Secondary analyses

All four use only settings already fixed in section 2. None is a verdict on the model.

| | Analysis | Exactly how | What is said |
|---|---|---|---|
| S1 | **Original word-only TF-IDF baseline** as a reference point | Refit `fit_tfidf_baseline` (`clausetriage/models/naive/tfid_baseline.py`, default settings: 10,000 word 1-2 grams, English stop words, balanced logistic regression) on the same 260 training contracts and chunks; thresholds are the saved calibration-tuned `results/word_char_tfidf_nested/word_tfidf_thresholds.json`, unchanged. Before the data is read, the refit must reproduce the saved seed-42 calibration probabilities within 1e-5. Same metrics; the word+char minus word-only difference gets a paired interval (same draws). | "Word+char beats the original baseline on test" only if the paired macro-F1 interval is above 0; "no detectable difference" if it contains 0; "the baseline is better" if it is below 0. Development reference: +0.072 mean (5 of 5 seeds). |
| S2 | **Contract-level presence** ("does this contract contain category X?") | Per contract and category: gold = any positive chunk; score = highest chunk probability; detected = score >= the same threshold (that is, any chunk detected). Per-category P/R/F1/AUPR over contracts, macro-F1 (41) and macro-AUPR, with intervals. | Descriptive, next to the development dry-run value on the 82 seed-42 contracts (section 9). |
| S3 | **Triage ranking stability** under `v2-team-proposed` | As `scripts/evaluate_triage.py`: detected clauses (with evidence) and CUAD gold answers scored as if detected perfectly, both ranked by `aggregate_contracts`; Spearman, largest rank move and top-10 overlap for the triage score, high-count and worst-clause rules; plus a bootstrap interval for the triage-score Spearman. | Measures how far detection errors move the ranking, **not** whether the ranking matches a reviewer (no human reference exists). Development: Spearman 0.777 on 82 contracts. |
| S4 | **Evidence grounding** | From `clauses_from_probabilities`: share of detected clauses whose evidence could not be grounded (Unknown rate); share of grounded quotes overlapping a gold answer of the same category, overall and on correctly detected chunks. | Descriptive, next to the development dry-run values. |

Also recorded, without interpretation: chunk and contract counts, the share of gold spans inside a
single chunk, and CPU timings for chunking and prediction on this machine.

**Integrity checks inside the run:** every contract is also scored through
`ContractInferencePipeline` (the path the API serves), and its chunks, probabilities and detected
clauses must equal the evaluated ones. A mismatch stops the run before any metric is computed.

## 7. Not done, whatever the result

No threshold, weight, chunker or model change; no refit except S1 as defined; no exclusion of
categories or contracts; no alternative macro definition promoted to the headline; no
re-running with other bootstrap seeds or replicate counts; no subgroup search; no look at test
predictions or per-contract outputs before every output file is written; no second run. The
encoder is not evaluated (its checkpoints are not in the repository). Any analysis asked for after
the results are seen goes in a separate "Post hoc" subsection, labelled as such.

## 8. Preflight: structure only

Before the run, `--preflight` reads the test file's structure and writes
`results/final_test_evaluation/preflight.json`. It computes no prediction and prints no contract
text. It records the file's SHA-256, size and git blob id; top-level, entry, paragraph, question and
answer keys; the number of contracts, paragraphs per contract and questions per contract; whether
question ids carry the `_N` suffix (the training file does, one question per answer); the
category names derived from question ids; answer counts, empty answers, duplicate answers, and how
many answers are grounded (`context[start:start + len(text)] == text`); contexts containing CRLF;
whether `load_cuad` succeeds (exception type only); and how many contracts share a title or an exact
text with each seed-42 partition of the training file.

**Pass criteria:** 102 contracts; exactly one paragraph each; unique titles; no category name
outside the 41; every answer non-empty and grounded; no title or text shared with the 260
training or 66 calibration contracts; `load_cuad` succeeds; the git blob equals the pinned one.
Overlap with the 82 development-evaluation contracts does not fail the preflight (those contracts did
not shape the model) but is reported.

If the preflight fails, the run does not start. The team decides a fix (for example, a loader
change for a different id format), records it as a dated amendment in section 11 and commits it,
and runs the preflight again. No prediction exists at that point, so this does not compromise the
evaluation. If titles or texts are shared with the training file, the primary analysis still uses
all 102 contracts (the split is fixed), and the overlap is reported as a limitation.

## 9. Development dry run (evidence that the pipeline is right)

The sealed run differs from the dry run only in `--data`, `--output` and the opt-in flag. The dry
run evaluates the 82 seed-42 development-evaluation contracts, written as CUAD JSON in split order
by `--write-development-holdout` (git-ignored, under `outputs/`). Results are in
`results/final_test_dry_run/`.

The dry run ran on 2026-11-18 at commit `e892f34` (regenerated after the amendment in section 11; the first BCa run at `20f7a1c` gave identical numbers) with a clean tree, 10,000 replicates and the
registered seed. (An earlier dry run at `c931157` used percentile intervals. It was discarded when the
interval method changed, see section 3; its point estimates were identical.)

**The pipeline reproduces the saved development run exactly**

| Check | Result |
|---|---|
| Labels of the 2,196 chunks vs. saved `word_char_tfidf_evaluation.npz` | identical |
| Bundle probabilities vs. saved run | max difference 4.8e-7 (float32); 0 threshold decisions changed |
| Macro-F1 / macro-AUPR vs. saved seed-42 run | 0.533067 / 0.597120, equal to the saved values to every digit |
| Word-only refit vs. saved run | max difference 1.9e-11; 0 decisions changed; macro-F1 0.476024, macro-AUPR 0.507549 (equal) |
| Triage vs. `results/contract_triage/report.json` | Spearman 0.7768, largest move 50, top-10 overlap 2 (identical, and identical for the high-count and worst-clause rules) |
| Pre-data calibration check | bundle 3.6e-7 (0 decisions changed); word-only 1.4e-11 (13 of 77,859 decisions changed, all on calibration chunks whose probability *is* the threshold, so a 1e-11 shift flips them) |
| Serving parity | 82 of 82 contracts identical through `ContractInferencePipeline` |
| Gold spans inside one chunk | 1,994 of 2,005 (99.5%) |

**Development values for the secondary analyses** (seed-42 development contracts; these are the
references that test values are shown next to)

| | Development dry run (82 contracts) |
|---|---|
| Primary macro-F1 | 0.533 [0.505, 0.569]; reading "consistent", point within the development range (it equals the range maximum, because this is the seed-42 split itself). Under the original rule it read "higher than development", which prompted the amendment in section 11 |
| Primary macro-AUPR | 0.597 [0.546, 0.617]; reading "consistent" |
| S1 word-only macro-F1 / macro-AUPR | 0.476 [0.449, 0.508] / 0.508 [0.464, 0.526] |
| S1 word+char minus word-only | macro-F1 +0.057 [0.033, 0.083]; macro-AUPR +0.090 [0.067, 0.114] |
| S2 contract-level macro-F1 / macro-AUPR | 0.670 [0.641, 0.709] / 0.779 [0.726, 0.804] |
| S3 triage Spearman / largest move / top-10 overlap | 0.777 [0.652, 0.862] / 50 / 2 |
| S4 Unknown rate; grounded quote overlaps gold (all / correct chunks) | 0.192 (293 of 1,529); 0.383 / 0.601 |
| Per-category rule (dev mean outside the interval) | 0 of 32 reported categories |

On this machine, chunking took 19 s, bundle prediction 4.8 s, the serving-parity pass 25 s, and the
bootstrap with the jackknife 15 minutes. The whole run, including the pre-data checks, took about
18 minutes.

## 10. Guarding the run, failures and re-runs

**Guards in the script**
- `test.json` is read only with `--sealed-test-run`, only from `data/cuad/test.json`, and the
  results go only to `results/final_test_evaluation/`. `CUADv1.json` and zip archives are always
  refused. The flag with any other file is refused. All of this is checked before any file is opened.
- The sealed run refuses to start if tracked files have uncommitted changes, if this protocol is not
  committed, if no committed, passing `preflight.json` exists, if the data's SHA-256 differs from the
  preflight's, or if `report.json` exists on disk **or anywhere in git history**.
- The number of bootstrap replicates cannot be overridden in the sealed run.
- Nothing about a metric is printed until every output file is written. `report.json` is written
  last, and its existence marks a completed run.

**What counts as "the run happened":** the moment the script appends an attempt to
`run_attempts.json`. That is after the pre-data checks (pinned files, bundle, partitions, word-only
refit, calibration reproduction) and before the test file is read for evaluation. The preflight is
not the run.

**Failure rules**
1. A failure before an attempt is logged (pre-data checks, environment) is not a run. Fix it and
   start again; record what happened in the Results section.
2. A crash after an attempt is logged but before `report.json` exists counts as **before any
   metric was produced**, because the script shows nothing about the metrics until all files are
   written. It may be re-run once the cause is fixed. The fix may not touch any setting in section 2
   or any metric definition. Commit it, then run again with `--resume-after-crash "<what failed, what
   was fixed>"`. The reason is recorded in `report.json` as a deviation. If the traceback happened to
   display a metric or prediction value, that is also recorded as a deviation, and nothing is changed
   because of it.
3. Once `report.json` exists, the result stands. There is no second run, even if something fails
   afterwards (for example, printing the summary).
4. If a bug in the evaluation code is found after the result exists, the registered result is still
   reported. A corrected figure may be added next to it, labelled as a post hoc correction with the
   reason. It never silently replaces the registered one.
5. Any departure from this protocol is listed under "Deviations" in the Results section.

## 11. Phase 2 procedure

From the worktree root, on a clean tree at the final phase-1 commit, with
`models/word_char_tfidf.joblib` present and the tokenizer cached (Git Bash):

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m scripts.evaluate_final_test --data data/cuad/test.json --output results/final_test_evaluation --sealed-test-run --preflight
git add results/final_test_evaluation/preflight.json && git commit -m "test(eval): record the sealed test-set preflight"
python -m scripts.evaluate_final_test --data data/cuad/test.json --output results/final_test_evaluation --sealed-test-run
git add results/final_test_evaluation && git commit -m "feat(eval): add the sealed test-set results"
```

Then fill in section 12 from `summary.md` and `report.json` using the sentences in section 5.

**Amendments**

- **2026-11-18, reading rule (section 5).** The team decided this before the preflight and before
  any test data was read. The original rule compared the test interval with one fixed number, the
  five-seed development mean, and ignored that the development splits themselves vary (macro-F1
  0.473-0.533). On the development dry run, the seed-42 split read "higher than development" for
  macro-F1, although it is one of the five splits. The reference is now the range of the five
  splits: "consistent" when the test interval overlaps the range, "lower" when it lies entirely
  below it, "higher" when it lies entirely above it, applied to macro-F1 and macro-AUPR with their
  own ranges. The point estimate, the five-seed mean and their difference are still reported, and
  the "below / above every development split" tag is kept for the point estimate. The per-category
  rule is unchanged. The dry run was regenerated with the amended code: its numbers are unchanged,
  and only the macro-F1 reading label changed.

## 12. Results

Sealed run of 2026-11-18, commit `2ea0619`, one attempt. Outputs are in
`results/final_test_evaluation/` (`summary.md`, `report.json`, per-category and contract-level CSVs,
raw probabilities). Intervals are 95% BCa contract-bootstrap intervals (section 2).

**Primary (section 5 sentences)**

- On the 102 test contracts, macro-F1 was 0.539 (95% CI 0.514-0.595), consistent with development:
  the five development splits ranged from 0.473 to 0.533 (mean 0.504; difference +0.035). The point
  estimate is above every development split.
- On the 102 test contracts, macro-AUPR was 0.608 (95% CI 0.567-0.641), consistent with development:
  the five development splits ranged from 0.531 to 0.597 (mean 0.563; difference +0.044). The point
  estimate is above every development split.

| Development bucket | Categories | Test mean F1 | Dev mean F1 | Test mean AUPR | Dev mean AUPR |
|---|---:|---:|---:|---:|---:|
| Common (30+) | 19 | 0.650 | 0.653 | 0.702 | 0.696 |
| Uncommon (10-29) | 13 | 0.500 | 0.480 | 0.559 | 0.511 |
| Rare (<10) | 9 | 0.361 | 0.224 | 0.462 | 0.366 |

Support on test: 35 categories reported; 5 with insufficient support (Joint Ip Ownership,
Non-Disparagement, Unlimited/All-You-Can-Eat-License, Most Favored Nation, Source Code Escrow);
1 unscorable (Price Restrictions, no test positives; it counts as F1 0 in macro-F1).

Per-category rule (section 5): of the 35 reported categories, 2 are worse on test than in
development (Document Name, Effective Date) and 3 are better (Affiliate License-Licensee,
Affiliate License-Licensor, Non-Compete). With 41 intervals, about two will fall outside by chance.

**Secondary (section 6 wording)**

- S1: Word+char beats the original baseline on test. Word-only macro-F1 0.480 (0.459-0.524) and
  macro-AUPR 0.524 (0.486-0.559); the paired difference is +0.058 macro-F1 (0.040-0.077) and +0.083
  macro-AUPR (0.064-0.104). Development: +0.072 mean.
- S2: Contract-level presence macro-F1 0.678 (0.651-0.736) and macro-AUPR 0.794 (0.751-0.823), over
  40 categories present in at least one test contract. Development dry run: 0.670 / 0.779.
- S3: Triage-score Spearman against perfect detection 0.777 (0.648-0.863), largest rank move 64,
  top-10 overlap 4 over 102 contracts (high-count rule 0.546, worst-clause rule 0.729). This measures
  how far detection errors move the ranking, not whether it matches a reviewer. Development: 0.777,
  50, 2 over 82 contracts.
- S4: Unknown rate 0.230 (462 of 2,013 detected clauses). A grounded quote overlaps a gold answer
  0.364 of the time overall and 0.583 on correctly detected chunks. Development dry run: 0.192;
  0.383 / 0.601.

**Preflight:** passed on the first run (`preflight.json`, committed in `2ea0619` before the run).
The file had 102 contracts with one paragraph each and 41 questions each (every category exactly
once; question ids without the `_N` suffix). All 2,643 answers were grounded; none were empty or
duplicated. The git blob equals the pinned one. No titles or texts are shared with any of the 408
training-file contracts.

**Integrity:** the pinned files, bundle hash, thresholds and partition digests all matched; the
calibration reproduction was 3.6e-7 (bundle) and 1.4e-11 (word-only); serving parity held on 102
of 102 contracts.

**Deviations:** none. The run used the registered settings, on one attempt, without
`--resume-after-crash`. The one change to this protocol, the reading rule, was a dated amendment
made before the preflight (section 11). The machine was suspended for about nine and a half hours
during the bootstrap. This lengthened the run but does not affect the seeded results.

## 13. Disclosures and known limitations, fixed before the run

- On 2026-11-17 a repository-wide text search for a word matched `test.json` and printed a match
  count for it. No content was displayed or used. The report repeats this disclosure.
- The released model was trained on 260 contracts, not the full 408 in the training file. A model
  refitted on more data might do better, but it would be a new, unevaluated model. This evaluation
  measures the model that is served.
- Risk rankings have no human reference. S3 measures detection error only.
- Thresholds were tuned on 66 contracts. Rare categories have 4-9 calibration positives, and their
  thresholds transfer poorly (`docs/error-analysis.md`).
- The bootstrap captures contract sampling only. It does not capture training randomness or the
  choice of split seed.
- The test set is a single sample of 102 contracts from the same CUAD release. It says nothing
  about contracts from other sources or about text extracted from PDFs.
