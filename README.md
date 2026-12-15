# Accenture Contract Review Challenge

Research project exploring automated identification of contract clauses and supporting evidence using the Contract Understanding Atticus Dataset (CUAD). The repository contains data preparation, classifier baselines, alternative model experiments, evaluation reports, a rule-based risk-scoring layer, and a local prototype for uploading, ranking and reviewing contracts. The [final report](docs/final-report.md) summarizes the results, limitations and an estimate of reviewer time saved.

> **Status:** Research/prototype work, not a production legal-review system. The risk-scoring signals and weights are set by the team and have not been validated by a legal expert; outputs must not be used as legal advice or operational triage.

## Team Members

Contributions below are taken from merged PRs and commits on `main` plus GitHub issue assignments, mapped from GitHub handles to the names used here (DasEd955 = Edward Hu, vaxope = Stanley Huang, Gumwen = Osamwengumwenro Oni-Ojo, nyabando116 = Ruvarashe Nyabando, norafarhan = Nora Farhan, sebastbernal2-ship-it = Sebastian Bernal-Orta, areebahiqbal05 = Areebah Iqbal). Issue assignments describe expected scope; the shipped work is listed by PR.

Status notes: PR #48 (token-aware chunking prototype) and #47 (connect the data pipeline) were closed unmerged; #46 (move the baseline onto shared label preparation) was closed unmerged; PR #56 (category cue boosts for TF-IDF) was closed unmerged as a null result, recorded in [docs/category-cue-boost.md](docs/category-cue-boost.md) (#83); issue #25 (risk-signal decision) is closed, and the signals and weights shipped in PR #62.

| Name | Role and contributions |
|---|---|
| Edward Hu | Project architecture, delivery and the largest share of `main`. Architecture and docs: #38, #39, #40, #42, #60, #68, #77 (final report, README, license). Pipeline: #41 evidence schema, #44 chunk schema and chunker, #45 CUAD loader and labels, #63 ingestion. Models and eval: #43 baseline fix, #67 and #72 encoder runs, #75 sealed test evaluation, #66 and #74 advisor packet (added, then removed). Registry/store: #64 clause register, #65 run store. API/UI and review: #69 API, #71 and #73 reviewer page, #70 review queue and feedback. Risk and CI: #62 `v2-team-proposed` weights, #61 CI, #76 package rename and Docker. Also assigned #8, #17, #19, #21, #27, #32, #35, #36. Facilitated product management and delivery to the Accenture stakeholders. |
| Sebastian Bernal-Orta | Models and eval: #51 five alternative architectures (retrieval/reranking, GraphSAGE, contrastive prototypes, set prediction, sparse long-context) with provenance hardening, #52 tokenizer hardening, #53 legacy encoder findings, #54 TF-IDF and reranker fusion. Pipeline: #55 end-to-end inference, #80 and #85 `clausetriage.train` entry point with a saved TF-IDF bundle. Registry/store: #57 baseline bundle, MLflow registry and SQLite artifact-store foundation (in #51). Review: #79 and #87 opt-in uncertainty sampling in the review queue, API and reviewer page. Docs: #81 and #82 README, #84 evaluation-doc paths, #83 category cue-boost null result (from closed experiment #56). Assigned #14, #19, #32, #25. |
| Stanley Huang | Models: #37 TF-IDF baseline with threshold tuning (merged). Assigned evidence extraction (#22, closed), rule-based risk scoring (#23, closed), contract-level triage (#24) and the risk-signal decision (#25, closed). PR #46 was closed unmerged. |
| Areebah Iqbal | Initial CUAD EDA commits (not via PR). Assigned risk weights, clause-register export and reviewer UI (#28, #29, #30); the shipped versions of these landed through other contributors' PRs (#62, #64, #71). Also on #25. |
| Nora Farhan | Eval: #58 error analysis and a fix for per-category AUPR attached to the wrong categories, #59 threshold strategies for rare categories (issue #18, closed). Docs: #78 README edit. Assigned #24 and #33 (human-in-the-loop); the shipped review workflow is in #70, #79 and #87. Also on #25. |
| Osamwengumwenro Oni-Ojo | Pipeline: #50 sentence-aware chunking integrated into the CUAD pipeline, with batch-tokenization optimization and tests (merged); also CUAD distribution visualizations. PR #48 (token-aware prototype) and #47 were closed unmerged. Assigned #11, #12, #13 (closed), #16 (closed). |
| Ruvarashe Nyabando | Pipeline/eval: #49 evaluation of token- and sentence-aware chunking (merged). Assigned #11, #12, #13, #16 (all closed), and #25. |

## Project Highlights

- **An end-to-end clause triage prototype.** Contracts uploaded as PDF, Word or text are split into passages, checked for the 41 CUAD clause categories, rated Low, Medium or High risk by team-set rules, and ranked for review. Each contract gets a clause register (CSV and JSON) whose quotes are exact contract text.
- **One sealed evaluation on unseen contracts.** The released word and character TF-IDF model scored macro-F1 0.539 (95% interval 0.514 to 0.595) and macro-AUPR 0.608 (0.567 to 0.641) on the 102 CUAD test contracts, read once under a protocol fixed in advance. Both are consistent with development.
- **A tested negative result.** A fine-tuned DistilRoBERTa encoder lost to the TF-IDF model on all five development splits, and seven other neural designs did not robustly beat it.
- **Stated limits.** The risk ratings have not been validated against a reviewer or a legal expert, evidence quotes are weak, and the reviewer time saved is an estimate, not a measurement. See the [final report](docs/final-report.md).

## Setup and Installation

The project uses Python 3.12 and the dependencies in `requirements.txt`.

```bash
git clone https://github.com/Break-Through-Tech/Accenture-1R-contract-review-challenge.git
cd Accenture-1R-contract-review-challenge
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .        # the clausetriage package itself, editable
```

The code is the `clausetriage` package. Commands run from the repo root (`python -m clausetriage.api`, `python -m scripts.<name>`); the editable install also makes it importable from notebooks and other folders. It reads `data/`, `models/` and `results/` from the checkout, so install it with `-e`.

Several model experiments require the pinned DistilRoBERTa tokenizer and encoder. Download them once to the cache used by the scripts:

```bash
.venv/bin/python - <<'PY'
from transformers import AutoModel, AutoTokenizer
from clausetriage.chunking.token_chunker import TOKENIZER_NAME, TOKENIZER_REVISION
cache = ".venv/hf-cache"
AutoTokenizer.from_pretrained(TOKENIZER_NAME, revision=TOKENIZER_REVISION, use_fast=True, cache_dir=cache)
AutoModel.from_pretrained(TOKENIZER_NAME, revision=TOKENIZER_REVISION, cache_dir=cache)
PY
```

Run the tests (the same command CI runs, plus Ruff lint; see [`docs/development.md`](docs/development.md)) and reproduce the word/character TF-IDF comparison:

```bash
python .github/scripts/prefetch_hf_assets.py      # tokenizer files only, needed once by the tests
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -m pytest
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python -m scripts.evaluate_word_char_tfidf
```

The evaluation command uses the CUAD training split, a fixed contract-level train/calibration/evaluation protocol, and predeclared seeds. Individual architecture training commands and settings are documented in [`docs/README.md`](docs/README.md). Some neural experiments benefit from CUDA; CPU execution may be substantially slower.

### Demo UI

There are two pages. Both are prototypes. Their scores use the team-proposed `v2-team-proposed` risk weights, which have not been validated by a legal expert, and they are not legal advice.

- **Quick demo** (`python -m clausetriage.ui.app`): upload contracts (PDF, Word, text, or pasted text) to rank them for review, and see each contract's risky clauses with page numbers, highlighted quotes and the signals behind each score. Everything is scored in memory and nothing is saved. It needs only the small demo install.
- **Reviewer page** (`python -m clausetriage.api`, then http://127.0.0.1:8000/ui/): the full triage loop on stored data. Stored CUAD contracts and your uploads are ranked together, and you can open any contract's detail and download its clause register. You can edit and preview the risk weights, save them as a new version, and work through the review queue, recording verdicts. It needs the full install (it uses the SQLite artifact store). See [`docs/reviewer-ui.md`](docs/reviewer-ui.md).

To run only the quick demo, a smaller install is enough (no PyTorch, MLflow or SQLAlchemy; Python 3.12 or 3.13):

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -r requirements-demo.txt
python -m pip install -e .
python -m clausetriage.ui.app
```

If you already installed `requirements.txt`, just run `python -m clausetriage.ui.app`. Then open http://127.0.0.1:7860 and upload contracts, or click **Try the sample contracts** (from [`data/demo_contracts/`](data/demo_contracts/SOURCES.md)). Use **Clause register (CSV)** to download every scored clause.

For the reviewer page, after `pip install -r requirements.txt`:

```bash
python -m scripts.load_dataset_contracts --limit 10    # optional: score CUAD validation contracts into the store
python -m clausetriage.api                             # page at http://127.0.0.1:8000/ui/, API docs at /docs
```

- **Model:** on first run, the trained word/character TF-IDF model is downloaded from the GitHub Release [`model-word-char-tfidf-v1`](https://github.com/Break-Through-Tech/Accenture-1R-contract-review-challenge/releases/tag/model-word-char-tfidf-v1) to `models/word_char_tfidf.joblib` and checked against its SHA-256; the tokenizer (a few MB) downloads too. If the download fails, or the file doesn't load with your scikit-learn version, the UI builds the same model from the CUAD training data in the repo instead (a few minutes, once). To build it yourself, run `python -m scripts.build_model_bundle`; add `--register` to also log it to a local MLflow registry, then start the UI with `--registry-version latest`.
- **Scanned PDFs** need OCR, which is optional: `pip install pypdfium2 pytesseract` and install the [Tesseract](https://github.com/tesseract-ocr/tesseract) program. PDFs with a text layer need nothing extra.
- Evidence positions and page numbers refer to the text extracted from the file. Only load model files you built or downloaded from this repository, since loading one can run code.

### Docker

To try the reviewer page with only Docker installed:

```bash
docker compose up --build        # then open http://127.0.0.1:8000/ui/ (API docs at /docs)
```

The image has no PyTorch and holds the model and the tokenizer, so it starts without network access. The port is published on 127.0.0.1 only, because the API has no authentication, and the database is kept in a Docker volume across restarts. See [`docs/docker.md`](docs/docker.md) for how the model gets into the image, loading the CUAD development contracts, and removing everything again.

## What is in the repository

| Part | Where | What it does |
|---|---|---|
| Pipeline | `clausetriage/pipeline.py`, `chunking/`, `ingest/`, `inference.py` | CUAD or uploaded text (PDF, Word, text) to chunks to per-category probabilities at calibrated thresholds. |
| Evidence and risk | `evidence/`, `risk/` | Rule-based evidence quotes and 4-signal Low/Medium/High scoring. Weight sets `default_weights_v1.json` (placeholder) and `default_weights_v2.json` (`v2-team-proposed`, the default; see [risk weights](docs/risk-weights-v2.md)). |
| Clause register | `register/` | Per-contract register as CSV or JSON ([columns](docs/clause-register.md)); `python -m scripts.export_registers` writes them for the CUAD validation contracts. |
| Model registry and store | `registry/`, `store/` | Model bundle (`.joblib` with thresholds), optional local MLflow registry, and a SQLite artifact store for contracts, scores, weight versions and feedback ([docs](docs/model-registry-and-artifact-store.md)). |
| API and reviewer page | `api/`, `ui/` | FastAPI app (`python -m clausetriage.api`): contract upload/text, jobs, rankings, details, `register.csv` and `register.json` per contract, weight versions and preview, `/review/queue`, `/feedback`, `/health`, `/models` ([endpoints](docs/api.md)). The quick demo is `python -m clausetriage.ui.app`. |
| Review queue | `review/` | Items needing a human: Unknown predictions (no quote could be grounded) and reviewer conflicts, in a stable order ([docs](docs/feedback-review-queue.md)). Near-threshold misses (uncertainty sampling) are opt-in: `GET /review/queue?include_uncertain=true`, or **Include near misses** on the reviewer page's Review tab. `python -m scripts.export_feedback` exports verdicts. |
| Models | `models/naive/`, `models/encoder/`, `configs/` | TF-IDF baselines and the neural experiments. `python -m clausetriage.train --model encoder` fine-tunes the encoder from `configs/encoder.yaml` (override with `--config`); `--model tfidf` fits the TF-IDF baseline on the same split, tunes per-category thresholds on validation, and saves a model bundle to `artifacts/tfidf_bundle.joblib` (override with `--output`). The released word/character model is built by `python -m scripts.build_model_bundle`. |
| Scripts | `scripts/` | Evaluation and experiment drivers (`python -m scripts.<name>`). |
| Docker | `Dockerfile`, `compose.yaml` | Reviewer page and API without PyTorch ([docs](docs/docker.md)). |
| Tests and CI | `tests/`, `.github/workflows/ci.yml` | Ruff and pytest (Linux, Python 3.12, CPU torch) on every pull request and push to `main` ([docs](docs/development.md)). |

## Project Overview

This Break Through Tech AI Studio project, hosted by Accenture, explores multi-label contract-clause detection across CUAD's 41 categories, with evidence spans grounded in the original contract text. The research compares sparse text-classification baselines with retrieval, graph, contrastive, set-prediction, and long-context neural approaches. A separate rule-based risk-scoring prototype explores how detected clauses might be prioritized; its signal definitions and weights are not approved risk policy.

## Data Exploration

CUAD v1 contains 510 commercial contracts annotated for 41 clause categories. The prepared training file has 408 contracts; the separate test file has 102. The training-set EDA summary reports 22,450 category questions, 11,180 with answers and 11,270 without. Median contract length is 35,960.5 characters (5,357.5 words); 33 unusually long contracts were identified by the IQR rule and retained.

Experiments use contract-level partitions of the training file so chunks from a contract cannot cross partitions. The shared seed-42 split is 260 training, 66 calibration, and 82 evaluation contracts. **The supplied `data/cuad/test.json` was read once, for the sealed final evaluation on 2026-11-18 ([protocol and results](docs/final-test-evaluation.md)), and was not used for training, tuning or model selection.** See [`data/cuad/README.md`](data/cuad/README.md) for dataset provenance and [`data/cuad/EDA_SUMMARY.md`](data/cuad/EDA_SUMMARY.md) for the EDA details.

## Model Development

The word and character TF-IDF classifier is the main control and the released model. Experiments also include word-only and other sparse baselines, a fine-tuned DistilRoBERTa encoder, a contract-wide Transformer, category-query evidence attention, and five further architectures: retrieval/reranking, contract GraphSAGE, supervised contrastive prototypes, Hungarian-matched span set prediction, and local/global sparse contract context.

The repository also contains local MLflow registration, a SQLite artifact store, a local API and a reviewer page. These are a research prototype for one machine, not a deployed service. See the [research documentation index](docs/README.md) for model descriptions, commands, reports, and limitations.

## Results and Key Findings

**Final evaluation.** The released word + character TF-IDF model was evaluated once on the 102 contracts of `test.json`, under a protocol registered before the file was opened. Results are chunk-level, with 95% contract-bootstrap (BCa) intervals. Details are in the [final test evaluation](docs/final-test-evaluation.md) and the [final report](docs/final-report.md).

| Metric | Test (95% interval) | Development: five-split mean (range) |
|---|---|---|
| Macro-F1, 41 categories | 0.539 (0.514 to 0.595) | 0.504 (0.473 to 0.533) |
| Macro-AUPR | 0.608 (0.567 to 0.641) | 0.563 (0.531 to 0.597) |
| Original word-only TF-IDF, macro-F1 | 0.480 (0.459 to 0.524) | 0.432 (0.396 to 0.476) |

Both headline results are consistent with development under the registered reading rule. Common categories score far higher than rare ones (mean test F1 0.650 for the 19 common categories, 0.361 for the 9 rare ones). On the test contracts, 23% of detected clauses could not be backed by a grounded quote, and 36% of the quotes produced overlap the annotated answer. Risk rankings have no human validation: the team decided not to collect hand-ranked clauses, so agreement with a reviewer is not measured.

**Development comparison.** The seed-42 results below are chunk-level macro-F1 / macro-AUPR on the 82 development evaluation contracts. Thresholds are fit on calibration contracts only.

| Model | Macro-F1 | Macro-AUPR |
|---|---:|---:|
| Word + character TF-IDF control | **0.533** | **0.597** |
| Retrieval + reranker | 0.557 | 0.595 |
| Contract-wide Transformer | 0.496 | 0.507 |
| Category-query evidence model | 0.478 | 0.512 |
| Fine-tuned DistilRoBERTa | 0.451 | 0.476 |
| Contract graph network | 0.390 | 0.426 |
| Contrastive prototypes | 0.365 | 0.372 |
| Local/global sparse context | 0.142 | 0.131 |
| Hungarian-matched set prediction | 0.099 | 0.088 |

A five-seed follow-up found the reranker improves mean macro-F1 by 0.016 and wins four of five splits, but mean macro-AUPR is 0.006 lower and all per-seed paired contract-bootstrap intervals include zero. It is not established as a robust improvement. A TF-IDF plus reranker score-fusion prototype scored higher on both macro metrics across the same five splits, but those evaluation splits had already been inspected and the fusion remains exploratory. Do not promote it without an untouched approved holdout. A fine-tuned DistilRoBERTa encoder, trained on the same five splits, lost to the TF-IDF control on every split (macro-F1 lower by 0.063 to 0.082; see the [encoder comparison](results/encoder_vs_tfidf/vs_word_char_tfidf/summary.md)), mostly on categories with few examples. The other neural candidates did not outperform the TF-IDF control in these screening runs. These results are research comparisons, not evidence of production readiness or legal-review impact. Detailed metrics, protocol, and caveats are in each linked experiment report under [`results/`](results/) and its guide in [`docs/`](docs/).

Category-specific cue boosts for the TF-IDF model were a null result (mean +0.002 macro-F1 over five splits, intervals include zero) and were not merged; see [docs/category-cue-boost.md](docs/category-cue-boost.md).

Chunk-boundary and token-budget experiments (annotated-span containment, not classifier quality) are in the [chunking experiments guide](docs/chunking-experiments.md).

## Next Steps

- Collect reviewer judgement: hand rankings on a sample of contracts, to measure agreement between the risk rankings and a reviewer, and real verdicts through the review queue.
- Validate the risk signals and weights ([docs/risk-weights-v2.md](docs/risk-weights-v2.md)) against expert judgement before any real use; the risk scores are unvalidated.
- Improve evidence extraction and the rare-category thresholds. The test set has now been used, so any changed model needs new held-out contracts for its evaluation.
- Measure detection quality on text extracted from PDFs.
- Add authentication and time limits, and confirm deployment and data-governance requirements, before proposing use beyond a local machine.

## License

The project's code is released under the [MIT License](LICENSE), copyright 2026 The ClauseTriage contributors.

The CUAD dataset has its own license, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and attribution requirements; see [`data/cuad/README.md`](data/cuad/README.md). The MIT License does not cover the dataset, and the dataset license does not cover this project's code. The sample contracts in `data/demo_contracts/` come from the sources listed in [`SOURCES.md`](data/demo_contracts/SOURCES.md).

## References

- The Atticus Project, [Contract Understanding Atticus Dataset (CUAD)](https://www.atticusprojectai.org/cuad/) and [official repository](https://github.com/TheAtticusProject/cuad).
- Hendrycks et al., [CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review](https://arxiv.org/abs/2103.06268), NeurIPS 2021.
- Base encoder: [`distilbert/distilroberta-base`](https://huggingface.co/distilbert/distilroberta-base), pinned to the revision recorded in experiment configs and reports.

## Acknowledgements

- Accenture, which hosted this challenge, and Gopinath Kolluru, the challenge advisor.
- Break Through Tech AI Studio and Parth Dali, the team's AI Studio coach.
- The Atticus Project, for the Contract Understanding Atticus Dataset (CUAD).
