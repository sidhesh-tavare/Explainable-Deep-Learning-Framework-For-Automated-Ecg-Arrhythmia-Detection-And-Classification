# Agents / skills index

The project's Claude "agents" are **skills**: step-by-step playbooks that Claude Code loads on demand.
Their files live in **`FYP/.claude/skills/<name>/SKILL.md`**, not in this folder. Claude Code only
auto-loads skills (and `CLAUDE.md`) from the `.claude/` folder at the top of the directory it was started in.
Always **open Claude Code in `FYP/`**, not in `code/` or here.

You can trigger a skill by typing `/<name>` or by asking for the task in plain words (e.g. "log the last run").

| Skill | Use it when | Reads | Writes |
|---|---|---|---|
| `preprocess-mitbih` | Building, changing or checking the Objective 1 data stage | `code/src/ecgxai/{config,data/*}.py`, PhysioNet | `code/data/raw/mitdb/`, `code/data/processed/{mitdb_beats.npz,class_counts.csv}`, `docs_and_agents/planning/experiment_log.md` |
| `train-evaluate` | New or changed config, smoke test, local training run | `code/configs/*.yaml`, `code/src/ecgxai/` | `code/results/runs/<id>/`, `code/results/experiments.csv`, `code/results/smoke/` |
| `log-experiment` | Right after any non-smoke run ("what did we get?") | `code/results/experiments.csv` | `code/results/RESULTS.md`, `docs_and_agents/planning/experiment_log.md`, `CLAUDE.md` §2, `planning/PLAN.md`, `planning/next_to_do/03_checklist.md` |
| `kaggle-run` | Training is too slow on the CPU (seeds, CV, SHAP) | `code/{src,configs,scripts}`, npz | `code/dist/kaggle_code/` (bundle), merged `code/results/` |
| `report-sync` | Writing report or PPT tables, figures and paragraphs | `code/results/`, `docs_and_agents/reports/`, `literature/papers/literature_review.csv` | new versioned files in `docs_and_agents/reports/drafts/report_and_ppt_filled/` (never in `submitted/`) |
| `viva-explain` | Teaching a stage or result for the viva | code, results, literature CSV | appends to `docs_and_agents/studyguide/FYP_Study_Guide.md` |

## Typical flow
`preprocess-mitbih` → `train-evaluate` (or `kaggle-run`) → `log-experiment` → `viva-explain` → `report-sync`

## Other project documentation
- `../../CLAUDE.md`: project rules, status snapshot and directory map. Read it first.
- `../planning/`:
  - `PLAN.md` (milestones)
  - `PIPELINE.md` (data/code contracts)
  - `experiment_log.md`
  - `next_to_do/` (Scope v4 and checklist)
- `../progress/PROGRESS_LOG.md`: timestamped log of every action (append-only).
- `../action_plan/ACTION_PLAN.md`: dated next steps.
- `../studyguide/FYP_Study_Guide.md`: teaching notes (append-only).
- `../literature/papers/`: sorted papers, `index.csv`, `literature_review.csv` (the citation source).
- `../reports/`:
  - `submitted/` (read-only)
  - `drafts/` (working versions and build scripts)
  - `templates/`

## Adding a new skill
Create `FYP/.claude/skills/<name>/SKILL.md` with `name:` / `description:` frontmatter.
Then add a row to the table above and to `CLAUDE.md` §10.
