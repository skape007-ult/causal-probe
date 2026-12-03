# Working notes and decision log

These files are the project's own working notes, kept for transparency. You do not need them to understand or check the results: start with the [README](../../README.md), [RESULTS.md](../../RESULTS.md) and the [report](../../report/report.md).

They are dated records, so a later entry may supersede an earlier one. Moving them here changed nothing in them but file paths.

| File | What it is |
|---|---|
| [`decision_log.md`](decision_log.md) | The numbered decisions (D1 to D37): what was decided, the alternatives, why, and what would have changed it |
| [`../log.md`](../log.md) | The lab notebook: what was expected before each experiment, and how the result compared |
| [`handoff.md`](handoff.md) | State of the project at version 1.0, the plan for the next phase, and a list of things to verify by hand |
| [`progress.md`](progress.md) | Status notes written during the work, newest first |
| [`results_md_queue.md`](results_md_queue.md) | Proposed changes to the wording of `RESULTS.md`, with reasons and the owner's answers |
| [`claim3_proposed_rewording.md`](claim3_proposed_rewording.md) | The options considered for the wording of the third claim, with the evidence for and against |
| [`commit_map.md`](commit_map.md) | Old and new commit hashes from the one history rewrite, on 15 November 2026 |
| [`queues/`](queues/) | Shell scripts that ran one-off job queues on the laptop. `scripts/run_all.sh` is the script that regenerates the results |

The raw reports of the independent reviews are one level up, in [`notes/`](..), as `audit_*_raw.md` and `claims_pass_*_raw.md`. They were not changed when these files were moved, so they still use the old paths: before the repository was tidied in December 2026 the Markdown files above were directly in `notes/`, and the queue scripts were in `scripts/`. One message printed by `scripts/kaggle_ingest.py` also names the old path of `progress.md`.
