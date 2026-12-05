# causal-probe

**[Results in one page](RESULTS.md)** · [Check in 5 minutes](#check-the-headline-in-5-minutes) · [Full report](report/report.md) · [Background and figure guide](EXPLAINER.md) · [Reproduction](#reproduction)

**The question.** Small language models often answer formal causal-reasoning questions wrongly. When they do, can the correct answer still be read from their internal activations, and do they use it?

This repository tests that on two benchmarks, Corr2Cause and CLadder, with linear probes, steering and activation patching. It was run on an 8 GB laptop plus free Kaggle and Colab GPU sessions.

## What was found

1. **A probe's accuracy for the correct answer means nothing until it is compared with what the text alone gives away.** On the official Corr2Cause test split, a classifier that sees only the hypothesis, never the premise, reaches AUROC {{benchmark_baselines.json|corr2cause_official_splits/test/hypothesis_only/auroc|ci}}. In all eight model × benchmark comparisons, the probe is below the strongest text-only classifier.
2. **With the hypothesis-only and premise-only shortcuts removed, a probe is about as accurate as a text lookup (models from 1.5B to 7B).** On the "debiased pool", a Corr2Cause item set where neither the hypothesis alone nor the premise alone predicts the answer, Qwen2.5-3B's probe has accuracy {{probe_content_qwen3b_c2c_debiased.json|baselines/gold_probe/accuracy|ci}}; a lookup of what the premise says about the two variables in the question has {{probe_content_qwen3b_c2c_debiased.json|baselines/B_binding_text_reference/template_x_statements_naming_the_pair/accuracy|est}}. The model's own answers, ranked across all items at once, are at chance (AUROC {{answer_bias.json|qwen3b/c2c_debiased/auroc|ci}}).
3. **No intervention shows that what a probe reads is what the answer is computed from.** Steering along a correct-answer direction was compared with 20 matched control directions {{steering_controls_multiplicity.json|summary/all/n_comparisons|int}} times: it exceeds all its controls in {{steering_controls_multiplicity.json|summary/all/n_rank_1_in_absolute_slope|int}}, where chance gives {{steering_controls_multiplicity.json|summary/all/expected_rank_1_by_chance|num2}}, and none survives a correction for multiple comparisons. "No intervention shows" is not "unused".

Several earlier claims were retracted. [RESULTS.md](RESULTS.md) lists the main ones and why, and the limitations.

## Start here

| Read | What it gives you |
|---|---|
| [RESULTS.md](RESULTS.md) | The three findings with their numbers, caveats, retractions and limitations, on one page |
| [report/report.md](report/report.md) | Full detail: methods, every table and figure, reviews, limitations |
| [scripts/04_probes.py](scripts/04_probes.py) | Trains the linear probes at every layer, with shuffled-label, control-task and untrained-model controls |
| [scripts/14_benchmark_baselines.py](scripts/14_benchmark_baselines.py), [scripts/05b_probe_content.py](scripts/05b_probe_content.py) | The text-only baselines: on the benchmarks themselves, and side by side with the probe on the debiased pool |
| [scripts/07c_steering_controls.py](scripts/07c_steering_controls.py) | Steers along the correct-answer direction and along matched control directions |
| [scripts/08_patching.py](scripts/08_patching.py) | Copies activations between prompts that differ in one variable |

**To check a number,** find it in [report/RESULTS_template.md](report/RESULTS_template.md). Each number there is a placeholder that names its file in `results/` and the path inside that file. Under each table in the report is the name of its source file.

## Check the headline in 5 minutes

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skape007-ult/causal-probe/blob/main/repro/quickcheck.ipynb) · [`repro/quickcheck.ipynb`](repro/quickcheck.ipynb)

In Colab, choose *Runtime → Run all*. It needs only a CPU and no model weights, and takes about a minute on two CPUs. It recomputes the AUROC of finding 1 with this repository's code. It also checks that the simple text shortcuts are at chance on the debiased pool, and that prompt length still leaks there within a hypothesis type (AUROC {{probe_content_qwen3b_c2c_debiased.json|baselines/A_no_binding_interaction/template_x_prompt_length/auroc|ci}}). Each value is printed beside the committed one with a pass/fail line. It does not rerun probes, steering or patching.

## Reproduction

```bash
./scripts/run_all.sh
```

This regenerates every number, table, figure and document from saved activations and saved steering and patching outputs. It needs a CPU only and takes about eight hours on an 8 GB Apple M3. The saved activations are not in the repository. Building them, and rerunning steering or patching, needs a GPU: the laptop's own for the smaller models, a free Kaggle or Colab session for the rest.

<details>
<summary>All steps: environment, data, activations, GPU runs, final check</summary>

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

</details>

## Follow-up: fine-tuning study

A follow-up on branch [`exp/finetune`](https://github.com/skape007-ult/causal-probe/tree/exp/finetune) asks: when Qwen2.5-1.5B-Instruct is LoRA fine-tuned on Corr2Cause, what has it learned: the causal structure, or what can be had without it? It was pre-registered before any fine-tuned model existed and reviewed independently twice ([`finetune/PREREG.md`](https://github.com/skape007-ult/causal-probe/blob/exp/finetune/finetune/PREREG.md)); 21 models were fine-tuned. Its results write-up is a draft: it was audited (pass with conditions, no blocking finding), and its wording waits for the owner's approval ([`finetune/notes/RESULTS_FT_draft.md`](https://github.com/skape007-ult/causal-probe/blob/exp/finetune/finetune/notes/RESULTS_FT_draft.md)). It is reported separately from this study.

## Models, benchmarks, licence

- **Models:** Qwen2.5-0.5B, 1.5B and 3B and Gemma-2-2B (probes, steering, patching); Qwen2.5-7B in 4-bit and Gemma-2-9B (answers, and probes on the debiased pool). All are the instruction-tuned versions.
- **Benchmarks:** [Corr2Cause](https://huggingface.co/datasets/causal-nlp/corr2cause) (Jin et al., 2024) and [CLadder](https://huggingface.co/datasets/causal-nlp/CLadder) (Jin et al., 2023).
- **Licence:** Code and documents: MIT (`LICENSE`). The benchmarks keep their own licences: Corr2Cause and CLadder are downloaded from their public releases by `scripts/download_data.py` and are not redistributed here.

## Folder map

| Path | Contents |
|---|---|
| `src/causal_probe/` | The library: data loading, prompts, activation cache, probes, steering, patching, statistics |
| `scripts/` | One script per analysis, numbered in running order; `run_all.sh` runs the ones that need no GPU |
| `results/` | The result files (JSON) that every number comes from, and the logs of the GPU runs |
| `report/` | The report, its tables, and the templates that `RESULTS.md`, this README and the report are built from |
| `figures/` | All figures. [EXPLAINER.md](EXPLAINER.md#how-to-read-each-figure) says how to read each one |
| `notebooks/` | One notebook per GPU run, pinned to the commit it ran at. [KAGGLE.md](KAGGLE.md) is the guide |
| `repro/` | The 5-minute check |
| `tests/` | Unit tests (`.venv/bin/python -m pytest`) |
| `notes/` | Working notes: the [lab notebook](notes/log.md), the [decision log](notes/process/decision_log.md) and other [process notes](notes/process/README.md), the [prior-work check](notes/prior_work.md), [problems found in the benchmarks](notes/upstream_issues.md), and the raw reports of the eighteen independent reviews and two claims passes (`audit_*_raw.md`, `claims_pass_*_raw.md`) |

## Status, and how this was made

**Status:** final, version **v1.0.1** (git tag `v1.0.1`, Sunday 15 November 2026; v1.0 differs only in the review count on the results page). The [results page](RESULTS.md) was checked sentence by sentence against the result files by an independent reviewer (`notes/audit_results_wording_raw.md`); every number on it is read from `results/*.json` when the documents are built, and the end-to-end script regenerated every number of the project on 14 to 15 November (`notes/log.md`). What is left for next week is in `notes/process/handoff.md`.

The layout and some sentences of the results page were simplified after v1.0.1, in December 2026. The three headline claims and all numbers are unchanged. The new wording has not had that sentence-by-sentence check.

**How this was made.** I directed this project with an AI coding agent, Claude Code, which wrote all of the code, ran the analyses and drafted every document, this README, `RESULTS.md` and the report included. The independent reviews mentioned throughout were done by fresh AI agents, not people. My part was the direction: I set the scope, priorities, compute limits and deadlines; made the decisions recorded as mine in `notes/log.md` (among them the rule that nothing unaudited goes on the results page), often by choosing among options the agent and reviewers put to me; and approved the wording of the v1.0 results page. I launched most of the Kaggle runs by hand. I did not write the code.

**What was fixed in advance.** The first criterion was written down before any probe was run. It passed in some cells and was then shown to be too weak. The stronger baselines, the debiased pool and the matched steering controls were added after seeing results. The full record is in [Appendix E](report/report.md#appendix-e-scope-and-pre-registration-record) and [Section 3.4](report/report.md#34-gold-label-vs-model-output-is-anything-represented-beyond-the-text) of the report.

<details>
<summary>Citations</summary>


- Jin et al. (2024). Can Large Language Models Infer Causation from Correlation? ICLR 2024. arXiv:2306.05836.
- Jin et al. (2023). CLadder: Assessing Causal Reasoning in Language Models. NeurIPS 2023. arXiv:2312.04350.
- Clarke et al. (2026). Evaluating Causal Reasoning in LLMs: A Case Study in the Challenges of Procedural Generation. arXiv:2610.38100.
- Hewitt and Liang (2019). Designing and Interpreting Probes with Control Tasks. EMNLP-IJCNLP 2019.
- Poliak et al. (2018). Hypothesis Only Baselines in Natural Language Inference. *SEM 2018.
- Gururangan et al. (2018). Annotation Artifacts in Natural Language Inference Data. NAACL-HLT 2018.
- Lieberum et al. (2024). Gemma Scope. arXiv:2408.05147.

</details>
