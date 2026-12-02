---
name: task-filter
description: Run the task-filter panels (a reconstruction keeping only what classification heads use; build, filter, eval, panel, compare against ASR / ICLabel) on a Choir backbone. Use when the user asks for task_filter_* panels or the multi / single-task filter.
---

# Task filter panels

Moved from CLAUDE.md (2026-12-01, /doctor): on-request panels, run with the qtome env (`/home/mamechin/anaconda3/envs/qtome/bin/python`).

```bash
# Task filter: a reconstruction keeping only what classification heads use (panels/shared/task_filter/fit.py). Panels of
# analyze.py pretrain, run on request (not in a preset). --filter-source 'multi' (multi-task filter: MI + P300 + SSVEP
# heads) or one dataset (single-task filter); needs loso cells <ds>_impute64_loso_seed1 (impute_missing_channels=true).
# Numbers: output/Choir/<backbone>/pretrain/analysis/filter/<source>/ (filter.pt, eval_*) and .../compare/; figures
# (filter_analysis_*, filter_<ds>_*, compare_*.png): <backbone figures>/filter/<source>/ and .../compare/
python analyze.py pretrain --run <backbone> --panel task_filter_build               # fit and save the filter (again)
python analyze.py pretrain --run <backbone> --panel task_filter_filter [--share 0.1]   # the filter alone: importance maps, power kept of white input
python analyze.py pretrain --run <backbone> --panel task_filter_eval [--filter-test mi p300 noise] [--target <ds> ...]
python analyze.py pretrain --run <backbone> --panel task_filter_panel --target <ds> [--share 0.1]
python analyze.py pretrain --run <backbone> --panel denoiser_ica [--nr-datasets TUAR TUEV PhysionetMI --nr-patients 8 --nr-windows 80]   # noise = ICA components ICLabel calls artifacts; every method read through that ICA; raw and ICLabel ground the pipeline
python analyze.py pretrain --run <backbone> --panel task_filter_compare --target <ds> [--single <source ds>]   # multi-task filter vs ASR / ICLabel (single-task filter only with --single: it lost)
```
