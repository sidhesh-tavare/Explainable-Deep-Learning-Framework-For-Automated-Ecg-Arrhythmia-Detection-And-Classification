---
name: log-experiment
description: After any non-smoke training run of the ECG XAI FYP, record and interpret it - regenerate code/results/RESULTS.md from code/results/experiments.csv, write a dated entry in docs_and_agents/planning/experiment_log.md, update CLAUDE.md status and the next-to-do checklist. Use right after a run finishes or when the user asks "what did we get".
---

# Log an experiment

Every completed run already appended a row to `code/results/experiments.csv` (done by `experiment.run`). This skill turns that row into knowledge.

## Steps
1. Regenerate the tables:
   ```bash
   PYTHONIOENCODING=utf-8 ./.venv/Scripts/python code/scripts/summarise_results.py
   ```
   `code/results/RESULTS.md` gets separate tables for inter-patient and intra-patient results (mean ± sd when there are several seeds).
2. Read the run's `metrics.json` and `figures/` (look at the confusion matrix PNG). Note:
   - test macro F1, accuracy, per-class F1, and **S and F recall**;
   - the biggest confusion (usually S → N inter-patient);
   - the best epoch vs epochs run (did it stop early or hit the cap?);
   - `val_records` for DS runs.
3. Append an entry to `docs_and_agents/planning/experiment_log.md` using its template: runs, protocol, what changed, result, interpretation, next.
   - Interpretation must compare like with like (same protocol). Explain *why*, in plain words a viva examiner would accept.
   - Negative or surprising results are written down honestly, with one hypothesis and how to test it.
   - Quote numbers by copying them from the CSV or JSON, never from memory. Use 2 decimals in %.
4. Update `CLAUDE.md` §2 (status snapshot) and `docs_and_agents/planning/PLAN.md` milestone status. Tick `docs_and_agents/planning/next_to_do/03_checklist.md`.
5. If a result will go in the report, mention it to the user and suggest the `report-sync` skill.

## Sanity flags (stop and investigate before logging as a result)
- Inter-patient macro F1 ≥ intra-patient macro F1 → probably leakage or a split bug.
- A class with support 0 in val or test.
- Validation F1 far above test F1 on the random split (should be similar).
- Results that cannot be reproduced with the same seed (beyond small GPU nondeterminism).
