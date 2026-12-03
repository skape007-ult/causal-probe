# causal-probe

**[Results in one page](RESULTS.md)** · [Check in 5 minutes](#check-the-headline-in-5-minutes) · [Report](report/report.md) · [Start here](EXPLAINER.md) · [Reproduce](#reproduction) · [Next phase and checks](notes/process/handoff.md)

Do small open-weight language models internally represent the correct answer to formal causal-reasoning questions that they answer wrongly? A probing, steering and patching study on Corr2Cause and CLadder, run on an 8 GB laptop plus free Kaggle and Colab GPU sessions.

## Check the headline in 5 minutes

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skape007-ult/causal-probe/blob/main/repro/quickcheck.ipynb) · [`repro/quickcheck.ipynb`](repro/quickcheck.ipynb)

Open it in Colab and choose *Runtime → Run all*. It needs a CPU only, no model weights, and takes about a minute on two CPUs. It downloads the official Corr2Cause files from Hugging Face at the pinned revision and recomputes three things with this repository's own code: claim 1's hypothesis-only AUROC on the official test split ({{benchmark_baselines.json|corr2cause_official_splits/test/hypothesis_only/auroc|ci}}); that hypothesis-only, premise-only and additive whole-prompt classifiers are at chance on the debiased pool; and that prompt length still leaks within a hypothesis type there (AUROC {{probe_content_qwen3b_c2c_debiased.json|baselines/A_no_binding_interaction/template_x_prompt_length/auroc|ci}}). Each number is printed beside the value committed in `results/`, with a pass/fail line. The notebook does not rerun anything that needs a model (probes, steering, patching); for those, see [Reproduction](#reproduction).

**Status:** final, version **v1.0.1** (git tag `v1.0.1`, Sunday 15 November 2026; v1.0 differs only in the review count on the results page). The results page below was checked sentence by sentence against the result files by an independent reviewer (`notes/audit_results_wording_raw.md`); every number on it is read from `results/*.json` when the documents are built, and the end-to-end script regenerated every number of the project on 14 to 15 November (`notes/log.md`). What is left for next week is in `notes/process/handoff.md`.

**How this was made.** I directed this project with an AI coding agent, Claude Code, which wrote all of the code, ran the analyses and drafted every document, this README, `RESULTS.md` and the report included. The independent reviews mentioned throughout were done by fresh AI agents, not people. My part was the direction: I set the scope, priorities, compute limits and deadlines; made the decisions recorded as mine in `notes/log.md` (among them the rule that nothing unaudited goes on the results page), often by choosing among options the agent and reviewers put to me; and approved the wording of the v1.0 results page. I launched most of the Kaggle runs by hand. I did not write the code.

<!-- INCLUDE:RESULTS -->

The same page as a file: `RESULTS.md`. How the story unfolded, in plain language: `EXPLAINER.md`, "Start here".

## Further results (not headline claims)

- **Behaviour.** The four smaller models answer both benchmarks at or near chance; part of that is answer bias, and the bias-free ranking score is near 0.5 as well (table below). Qwen2.5-7B (4-bit) is at chance on the debiased pool when all items are ranked at once and follows validity weakly inside a hypothesis string (results page, claim 2).
- **Patching.** A change of one variable in the prompt reaches the answer position at 60 to 70% of the network's depth (four models). When the edit leaves the correct answer unchanged the answer logit moves by an amount of the same order as when it changes it (four models); in Qwen2.5-0.5B it moves as much, and its sign follows where the queried variable stands in the premise, not validity (a pattern that Qwen2.5-1.5B and Qwen2.5-3B do not reproduce): this locates where a prompt difference arrives, not where a judgement is made.
- **In the report's appendix:** logit lens, cross-model comparison, sparse-autoencoder features, attribution patching of components.

## What was pre-registered, what passed, what was retracted

- **Pre-registered** (written in the decision log before any probe was run, D11): on report-half items the model answers wrongly, gold-probe accuracy must exceed 0.5, a TF-IDF baseline and a template prior, by 95% confidence-interval lower bounds. Layer selection on one half of the premises, reporting on the other.
- **Passed as coded.** In the current result files that criterion is met for Qwen2.5-1.5B and Gemma-2-2B on CLadder, in variants also on Corr2Cause, and for all four models on the debiased pool. One cell (Qwen2.5-1.5B on Corr2Cause, as first run) was logged as a positive result on Thursday night.
- **Retracted** after an independent audit of code and results on Friday: the pre-registered baselines were too weak. The audit showed that the hypothesis string alone predicts {{benchmark_baselines.json|corr2cause_balanced_pool/baselines/hypothesis_only/accuracy|pct}} of labels in the pool, and that "accuracy above 0.5 on wrongly answered items" is not a chance test when those items are mostly one class.
- **Added after seeing results** (and therefore not pre-registered): the hypothesis-string, question-only and parsed-feature baselines (D18); the audited criterion, probe versus strongest text-only baseline (D19); the debiased pool (D21); the ladder of baselines on it (D25); matched steering controls (D24); the adjacency test, its second version and its transfer arm (D27, `notes/log.md` 13 November). Each of D18 to D25 can only make the claim harder to pass; the adjacency test is exploratory, and one of its changes made a positive reading easier (report 4.4, "Status"). The pre-registered analysis is still reported in full next to them.

## Headline tables

Behaviour, separating bias from chance:

<!-- TABLE:answer_bias -->

Probe versus strongest text-only baseline (report half):

<!-- TABLE:audited_verdict -->

What the text alone gives away on Corr2Cause (official splits):

<!-- TABLE:benchmark_c2c_official -->

## Other figures

![behaviour](figures/fig1_behaviour.png)
![probes](figures/fig3_probes_c2c_probe.png)

How to read each figure: `EXPLAINER.md`, section "How to read each figure".

## What this shows / what it does not

*Shows:*
- For these models, on these two benchmarks, a linear probe's above-chance accuracy for the gold label is almost entirely accounted for by what text-only classifiers extract from the prompt. On the debiased pool no probe's gain in accuracy over a text-only stack with one tuned setting is demonstrable for any of five models; gains in AUROC over that stack are one to two thousandths, with intervals that exclude zero for Qwen2.5-3B and Qwen2.5-7B only (report Section 3.6).
- On the released Corr2Cause data, a classifier that sees only the hypothesis ranks valid above invalid test items with AUROC {{benchmark_baselines.json|corr2cause_official_splits/test/hypothesis_only/auroc|ci}}; this follows from the benchmark's variable-naming construction (details and prior work: `report/benchmark_text_baselines.md`).

*Does not show:*
- That these models contain no causal-reasoning structure at all: a linear probe at three token positions is a limited instrument, and absence of evidence here is not evidence of absence.
- Anything about models that can do the task. Interventions ran on models of up to 3 billion parameters; Qwen2.5-7B and Gemma-2-9B were analysed for answers and probes only, and none of the six models can do the task.
- That any of these models "uses an adjacency feature": the one clear causal effect is at the answer position, where it shows only that the answer is there.
- That the benchmarks are unsuitable for their purpose. Zero-shot evaluation, which the benchmarks were designed for, cannot exploit a label prior it has never seen. The finding concerns classifiers trained on in-distribution items, which includes probes.

## Documents

| File | What it is |
|---|---|
| `RESULTS.md` | The one-page results shown at the top of this README |
| `EXPLAINER.md` | Start here. Concept primer, decision log, how to read each figure |
| `report/report.md` | Method, tables and figures per tier |
| `report/benchmark_text_baselines.md` | Stand-alone note on text-only baselines for the two benchmarks |
| `notes/log.md` | Dated lab notebook: expectation before each experiment, comparison after |
| `notes/upstream_issues.md` | Bugs and documentation gaps found on the way, with minimal reproductions (not filed) |
| `notes/prior_work.md` | Prior-work check for the benchmark note: what was opened, what was found, the queries |
| `notes/audit_*_raw.md`, `notes/claims_pass_*_raw.md` | The raw reports of the eighteen independent reviews and two claims passes |
| `notes/process/handoff.md` | What is finished, the next phase, and what to verify by hand before using any of this |
| `KAGGLE.md` | How to run the GPU part (first run and round 2) |

## Limitations

The short list is in the results page at the top; the full list is Section 7 of `report/report.md`.

## Reproduction

Everything below is for the tagged version: `git checkout v1.0.1`. Times are for the machine this was built on (an 8 GB Apple M3, CPU only for everything except cache building).

1. Environment (Python 3.12; torch 2.15 and transformers 5.22.2 were used):

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt -e .
```

2. Data (Corr2Cause and CLadder, from their public releases):

```bash
.venv/bin/python scripts/download_data.py
```

3. The text-only results, including claim 1's number, without any model (about 5 minutes):

```bash
.venv/bin/python scripts/14_benchmark_baselines.py
```

4. The activation caches. For Qwen2.5-0.5B, Qwen2.5-1.5B and Gemma-2-2B on a laptop (resumable; Gemma needs a Hugging Face token with the Gemma licence accepted, in `HF_TOKEN`; several hours):

```bash
./scripts/build_cache.sh
```

   For Qwen2.5-3B, Qwen2.5-7B, Gemma-2-9B and every intervention (steering, patching, the adjacency test, the held-out tests): the Kaggle notebooks in `notebooks/`, one per run, each pinned to the commit it was run at; `KAGGLE.md` lists them with their GPU, secret and running time. Each notebook writes its output to the kept output directory and a `STATUS.txt`; bring the downloads into `kaggle_out/<run>/` and ingest each with

```bash
.venv/bin/python scripts/kaggle_ingest.py --run <run name> --dir kaggle_out/<folder>
```

   The run names are in `KAGGLE.md`; the ingest refuses a run whose status is missing or not OK.

5. Every number, table, figure and document from the caches (CPU only; about eight hours on the laptop; one model at a time under a memory watchdog):

```bash
./scripts/run_all.sh
```

6. Check that nothing moved:

```bash
git status --short && git diff --stat
```

   On 14 to 15 November this regenerated every number that existed before identically (`notes/log.md`, entries of 20:30 and 07:34); interventions are not rerun by `run_all.sh`, which recomputes their statistics from the saved raw outputs.

## Licence

Code and documents: MIT (`LICENSE`). The benchmarks keep their own licences: Corr2Cause and CLadder are downloaded from their public releases by `scripts/download_data.py` and are not redistributed here.

## Citations

- Jin et al. (2024). Can Large Language Models Infer Causation from Correlation? ICLR 2024. arXiv:2306.05836.
- Jin et al. (2023). CLadder: Assessing Causal Reasoning in Language Models. NeurIPS 2023. arXiv:2312.04350.
- Clarke et al. (2026). Evaluating Causal Reasoning in LLMs: A Case Study in the Challenges of Procedural Generation. arXiv:2610.38100.
- Hewitt and Liang (2019). Designing and Interpreting Probes with Control Tasks. EMNLP-IJCNLP 2019.
- Poliak et al. (2018). Hypothesis Only Baselines in Natural Language Inference. *SEM 2018.
- Gururangan et al. (2018). Annotation Artifacts in Natural Language Inference Data. NAACL-HLT 2018.
- Lieberum et al. (2024). Gemma Scope. arXiv:2408.05147.
