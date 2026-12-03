# Results in one page

**Question.** When small language models answer formal causal-reasoning questions wrongly, is the correct answer nevertheless linearly readable from their activations, and is it used?

**Run:** Qwen2.5-0.5B, 1.5B, 3B and Gemma-2-2B on Corr2Cause and CLadder: probes against text-only baselines, steering, patching. Qwen2.5-7B (4-bit) and Gemma-2-9B: answers, and probes on the debiased pool.

**Checks:** Eighteen reviews by fresh reviewer agents; those of results were given code and files, not the conclusions. Numbers: `results/*.json`; caveats: [`report/report.md`](report/report.md).

**Terms.** A Corr2Cause item has a *premise* (which variables are correlated or independent) and a *hypothesis* (one causal claim).
- *Gold label*: the benchmark's answer, valid or invalid.
- *Debiased pool*: Corr2Cause items chosen so that neither the hypothesis alone nor the premise alone predicts the gold label.
- *Inside a hypothesis string*: comparing only items whose hypothesis is worded identically.
- *Adjacent*: the premise says the two queried variables are correlated, and no statement in it makes them independent.
- *Lookup* and *hand-written parse*: two text-only classifiers. The lookup sees the hypothesis type and the premise statements about the two queried variables; the parse also uses the rest of the premise.
- *Matched controls*: directions built in the same way as the gold-label direction, but from shuffled labels.

## Three headline claims

**1. A probe's accuracy for the correct answer means nothing until it is compared with what the text alone gives away.**
- *Number:* on the official Corr2Cause test split (21 premises), a classifier that sees only the hypothesis, never the premise, reaches AUROC {{benchmark_baselines.json|corr2cause_official_splits/test/hypothesis_only/auroc|ci}}.
- *Probes:* gold-label probes are below the strongest text-only classifier in all eight model × benchmark cells.
- *Figure:* [four of the eight cells](figures/fig5_confound_c2c_probe.png).

**2. With the hypothesis-only and premise-only shortcuts removed (prompt length still leaks within a hypothesis type), a probe on the activations of the models from 1.5B to 7B is about as accurate as a lookup of the premise statements about the two queried variables, and less accurate than a hand-written parse; ranked across all items at once, the models' answers are at chance.**

| On the debiased pool | Probe accuracy | AUROC of the model's answers |
|---|---|---|
| Qwen2.5-3B | {{probe_content_qwen3b_c2c_debiased.json|baselines/gold_probe/accuracy|ci}} | {{answer_bias.json|qwen3b/c2c_debiased/auroc|ci}} |
| Qwen2.5-7B | {{probe_content_qwen7b-4bit_c2c_debiased.json|baselines/gold_probe/accuracy|ci}} | {{answer_bias.json|qwen7b-4bit/c2c_debiased/auroc|ci}} |

Text-only accuracy, on the items the probes are scored on: lookup {{probe_content_qwen3b_c2c_debiased.json|baselines/B_binding_text_reference/template_x_statements_naming_the_pair/accuracy|est}}, hand-written parse {{probe_content_qwen3b_c2c_debiased.json|baselines/B_binding_text_reference/hand_parse_all_features/accuracy|est}}.

*Caveats, inside a hypothesis string:*
- The four smaller models' answers do not follow validity (AUROC {{answer_bias.json|gemma2b/c2c_debiased/within_hypothesis_string/mean_auroc|num2}} to {{answer_bias.json|qwen3b/c2c_debiased/within_hypothesis_string/mean_auroc|num2}}). They depend on adjacency of the queried pair.
- The 7B model's answers follow validity on average, weakly: AUROC within string {{answer_bias.json|qwen7b-4bit/c2c_debiased/within_hypothesis_string/mean_auroc|ci}}, about {{answer_bias.json|qwen7b-4bit/c2c_debiased/within_hypothesis_string/prompt_length_removed/quadratic_in_log_token_count/mean_auroc|num2}} with prompt length removed. The valid item of a premise gets the higher answer logit in {{answer_bias.json|qwen7b-4bit/c2c_debiased/within_hypothesis_string/valid_item_above_invalid_item_of_the_same_premise|pct1}} of premises (Qwen2.5-3B: {{answer_bias.json|qwen3b/c2c_debiased/within_hypothesis_string/valid_item_above_invalid_item_of_the_same_premise|pct1}}).
- Gemma-2-9B has the same raw figure ({{answer_bias.json|gemma9b/c2c_debiased/within_hypothesis_string/mean_auroc|num}}) and it is not shown beyond a response to prompt length ({{answer_bias.json|gemma9b/c2c_debiased/within_hypothesis_string/prompt_length_removed/quadratic_in_log_token_count/mean_auroc|num2}} with length removed).

![ladder](figures/fig13_debiased_ladder.png)

**3. No intervention shows that what a probe reads is what the answer is computed from.**
- *What was compared:* steering adds a direction to the activations and measures how far the answer logit moves (the slope). Steering along a gold-label direction was compared with 20 matched control directions {{steering_controls_multiplicity.json|summary/all/n_comparisons|int}} times (four models, two item pools, two tokens, two kinds of direction).
- *Number:* the gold direction exceeds all its controls in {{steering_controls_multiplicity.json|summary/all/n_rank_1_in_absolute_slope|int}}, where chance gives {{steering_controls_multiplicity.json|summary/all/expected_rank_1_by_chance|num2}}; on the debiased pool in {{steering_controls_multiplicity.json|summary/debiased_pool/n_rank_1_in_absolute_slope|int}} of {{steering_controls_multiplicity.json|summary/debiased_pool/n_comparisons|int}} ({{steering_controls_multiplicity.json|summary/debiased_pool/expected_rank_1_by_chance|num2}}). None survives a correction for multiple comparisons, and with 20 controls none could.

| The four that exceed their controls | Slope | Outcome |
|---|---|---|
| Qwen2.5-3B, end of the hypothesis, class-mean difference | {{steering_controls_qwen3b_c2c_debiased_hyp.json|real/gold_diffmeans/slope_per_s|signed}} | Tested again: p = {{steering_settle_qwen3b_c2c_debiased_hyp.json|primary_test/p_one_sided|num2}} |
| Qwen2.5-1.5B, end of the hypothesis, probe direction | {{steering_controls_qwen1.5b_c2c_debiased_hyp.json|real/gold_probe/slope_per_s|signed}} | Tested again: p = {{steering_settle_qwen1.5b_c2c_debiased_hyp.json|primary_test/p_one_sided|num2}} |
| Gemma-2-2B, answer position, probe direction | {{steering_controls_gemma2b_c2c_debiased.json|real/gold_probe/slope_per_s|signed}} (first by 3%) | Undecided |
| Qwen2.5-0.5B, original pool, class-mean difference | {{steering_controls_qwen0.5b_c2c_probe.json|real/gold_diffmeans/slope_per_s|signed}} | Undecided |

The first two were tested again by a rule fixed beforehand, refitted on the other half of the data. Both kept their sign and lay inside 500 controls.

*Caveats:*
- Taken together, the gold class-mean differences do rank above their controls (mean rank {{steering_controls_multiplicity.json|summary/all/mean_rank/gold_diffmeans/mean_abs_rank|num2}} of 21; 11 expected). At the answer position on the debiased pool, that is the answers' own within-question correlation with the label read back (three of four models) and does not show that validity is used. At the end of the hypothesis it is unexplained.
- Shifting items along the encoding of adjacency before the answer position is outside its controls in one of four models ([figure](figures/fig12_adjacency_end_of_hypothesis.png)). At the answer position it moves the answer the same way for every hypothesis type, which locates the answer.

<sub>Checked by (the reviews, or audits, are described in the [report](report/report.md#6-audits)): claim 1, audits 1 and 6; claim 2, audits 3, 5, 6, 11, 14, 16 and 18; claim 3, audits 2, 4, 5, 6, 8, 11, 15 and 17.</sub>

## What was retracted, and why

| Claim as first made | What was wrong | Caught by |
|---|---|---|
| "Qwen2.5-1.5B represents the answer but doesn't say it" | Baselines too weak: the hypothesis string alone predicts {{benchmark_baselines.json|corr2cause_balanced_pool/baselines/hypothesis_only/accuracy|pct}} of labels | Audit 1 |
| "The gold-probe direction is inert; the model-output direction flips answers" | One sign shown, three random directions, steps far beyond natural scale | Audit 2 |
| Two adjacency experiments: "erasing adjacency removes a sixth of the dependence, beyond all 20 controls" | The first "removal" left the property readable; the second used a control that could not fail | Audits 4 and 5 |

The other retractions, each with the review that caught it, are in [report Section 6](report/report.md#6-audits).

## Limitations

- Interventions on models of up to 3 billion parameters whose answers do not follow validity. The 7B model follows it weakly, was run in 4-bit quantisation, and was not intervened on.
- Inside a hypothesis type the pool still leaks through prompt length, which Gemma-2-9B's answers follow.
- Two benchmarks; linear probes. Nothing here says what a model that can do the task would show.
- Claim 3: four models, three of one family. "No intervention shows" is not "unused".
- The stronger baselines, the debiased pool, the within-string statistics and every corrected analysis were introduced after seeing results; the pre-registered analysis is reported next to them ([report Section 3.4](report/report.md#34-gold-label-vs-model-output-is-anything-represented-beyond-the-text)).
