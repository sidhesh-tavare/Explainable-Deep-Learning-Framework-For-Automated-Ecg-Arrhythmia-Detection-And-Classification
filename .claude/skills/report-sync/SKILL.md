---
name: report-sync
description: Turn ECG XAI FYP results (results/RESULTS.md, run metrics and figures) into report- and PPT-ready tables, figures and paragraphs for the final B.Tech report / slides, following the project's citation rules and the existing python-docx / python-pptx build scripts. Use when writing or updating any report chapter, slide, abstract or results section.
---

# Report and PPT sync

## Sources (read before writing)
- Results: `results/RESULTS.md`, `results/runs/<id>/metrics.json` and `figures/`, `docs/experiment_log.md`.
- Submitted mid-sem report (read-only, for style, structure and reference numbering):
  `submitted or under review/Final 6 Oct 2026/MidSem_Report_XAI_ECG.docx`. Read it with python-docx and `PYTHONIOENCODING=utf-8`.
- Latest working drafts and build scripts: `report_and_ppt_filled/` and `report_and_ppt_filled/scripts/`
  (`enrich_report_v2.py` renumbers captions and references; `build_ppt_v4.py` / `build_ppt_v5.py` rebuild decks from the report).
- Wording bank: `next to do/05_report_wording.md`. Templates: `templates/`.

## Rules
1. **Never edit** anything in `submitted or under review/` or an existing versioned draft. Always write a new file
   (`..._v6.docx`, `..._final_v1.pptx`) with a script in `report_and_ppt_filled/scripts/` that takes `<input> <output>`.
2. Never rebuild from `almost_final_report_and_ppt/`, because the user hand-edited later versions.
3. Numbers come only from `results/` (copy them, 2 decimals in %). Always say intra-patient or inter-patient next to each number.
4. Citations: inside the report use the **report's own** `[n]` numbering (its reference list). In study or planning notes,
   `[n]` = row of `papers/literature_review.csv` with `p.X` (PDF page) or "not stated in paper". If the PDF and CSV disagree, trust the PDF.
5. Figures: copy from `results/runs/<id>/figures/` into `report_and_ppt_filled/figures/` with a descriptive name
   (e.g. `M1_cnnlstm_rr_ds_confusion.png`). Captions must say the model, split and test set.
6. The final report must reconcile the mid-sem's **3 objectives** with Scope v4's **5 objectives** (CLAUDE.md §3).
   Propose the wording to the user. Never silently drop a promise (INCART, MC dropout): move it to Limitations / Future Work with a reason.
7. python-pptx: never add a second `<a:spAutoFit>` to a text box (PowerPoint then refuses to open the file). Keep the slide limit the user sets (mid-sem: 15).
8. After building, open-check the output: re-read it with python-docx/pptx, check that the figure/table count and numbering are consistent, and list what changed for the user.

## Typical outputs for Milestone 1
- Methodology: preprocessing table (from `docs/PIPELINE.md`), split description incl. the validation records, model table.
- Results: class-count table (`data/processed/class_counts.csv`), intra vs inter-patient comparison table, per-class table of the proposed model, confusion matrix figure, one paragraph of interpretation per table.
