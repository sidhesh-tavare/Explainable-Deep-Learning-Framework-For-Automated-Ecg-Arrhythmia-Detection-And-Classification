---
name: viva-explain
description: Teach a new ECG XAI FYP pipeline stage or result to the student from first principles by appending a section to docs_and_agents/studyguide/FYP_Study_Guide.md - intuition, worked numbers, code pointers, "Say it in the viva" boxes, likely examiner questions. Use when a stage is built or a result arrives, or when the user asks to understand/explain something for the viva.
---

# Viva explainer (study guide)

The student has basic ML knowledge and must defend every choice at the viva. The study guide is the teaching record.

## Rules
- `docs_and_agents/studyguide/FYP_Study_Guide.md` is **append-only**. Add a new numbered section at the end (continue the existing stage numbering)
  and add one line to the **progress log at the top** (date, what was added). Don't rewrite earlier stages unless the user asks.
- Read the progress log first and continue from its open questions.
- Citations: `[n]` = row in `docs_and_agents/literature/papers/literature_review.csv`, `p.X` = PDF page; if there's no page, write "not stated in paper".
- Numbers from our own runs come from `code/results/` (name the run_id). Never invent them.

## Section template
```
## <Stage>.<n> <Topic>
**What we did (one sentence).**
**Why (intuition first, no jargon):** ...
**Worked example with real numbers:** (e.g. RR: R peaks at 1000 and 1290 samples, 360 Hz → 290/360 = 0.806 s; record mean RR 0.80 s → feature 1.01)
**Where in the code:** `code/src/ecgxai/...:function`
**Our result:** table copied from code/results/RESULTS.md, with run_id
**What could go wrong / limitations:** ...
> **Say it in the viva:** "two or three sentences the student can say out loud"
**Likely examiner questions:**
1. Q ... → short answer
2. ...
```

## Good topics for Milestone 1
1. Why band-pass 0.5–40 Hz and filtfilt (zero phase).
2. Why a 252-sample window, and how it maps to P/QRS/T.
3. What RR intervals are and why S beats need them (premature timing). The worked example from `code/tests/test_preprocess.py` (R peaks 1000, 1290, 1574, 1760, 2120).
4. AAMI classes and why Q and the paced records are excluded.
5. Intra- vs inter-patient evaluation, and how the DS1 validation records are chosen.
6. CNN vs LSTM vs residual blocks, in pictures and words. Parameter counting (44,676 for the baseline).
7. Macro F1 vs accuracy, with a worked example on our class counts.
8. sqrt class weights: a worked calculation from our DS1 training counts.

Offer to quiz the student (5 questions, then feedback) after writing a section.
