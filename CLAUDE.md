# CLAUDE.md

Guidance for Claude Code in this repository. Canonical terms: `CONTEXT.md`. Design history is the Obsidian vault `docs/`:
`docs/notes/<cards|reports|decisions|paper>/` (cards = pre-registered experiments and plans, reports = results, decisions = the old ADRs; frontmatter + `[[wikilinks]]`),
`docs/figures/` (every figure the panels draw), `docs/files/<note>/` (scripts and tables a note cites), `docs/Home.md` (generated index). The vault is mostly not tracked in git.
How to write a note (templates in `docs/_templates/`, rebuild the index with `python -m tools.misc.doc_index`): `docs/agents/writing-notes.md`.
No new decision note (ADR) since 2026-10-07: an experiment's verdict goes in its card, the current state in this file.

**Name:** the model is **Choir** since 2026-12-01 (Qlet 2026-10-27 to 2026-11-30, Qtome before, MeSAE before 2026-10-06). Picture: every channel is a singer; at each patch the model writes a **chorus** of K = 32 **tunes** (waves shared by all channels), and each channel sings every tune at its own signed loudness (its gain); denoising leaves the off-key part of the tunes out. The unit is the **tune** (it was qlet, Q-atom, stamp), also in code identifiers since 2026-12-01 (`atom` before: `n_tunes`, `tune_power`, `TuneBank`, `model.tunes`, head folder `alltune`). Renamed the same day: code, folders (`model/Choir/`, `configs/Choir/`, `output/Choir/`), `model_params.Choir`, run names (`choir_*`, were `qlet_*`; the Expansion archive keeps the old names, `qlet_*` / `allatom` / `atom` files, user: notes call those runs `choir_*`), figure folders and the vault notes (old names inside old prose were rewritten too; 'Q-atom' / `qatom` history and plain prose 'atom' were kept). Checkpoints, head checkpoints and configs from before load through `IO/config.py` `legacy` / `legacy_ckpt` (Qtome / Qlet / qlet / atom names, state-dict keys `atoms.*`, stored paths); verified bit-identical on two backbones, a loso head and the token detector. The conda env, the repo folder, the GitHub repo and the `QTOME_*` environment variables keep the name `qtome`.

## Environment

Run everything with the `qtome` conda env: `/home/mamechin/anaconda3/envs/qtome/bin/python` (torch, mne,
moabb). A bare `python` is `base`, which has no `mne`/`moabb`: coordinates silently fall back to flat polar
values from `metadata.json` and MOABB loaders fail. The machine is CPU-bound (20 cores, one 12 GB GPU):
cap threads (`--threads`, `training_params.<mode>.num_threads`). Parallel jobs: 3 for unattended (overnight) queues,
2 while the user is working. Measured 2026-10-02 on tiny pretrains: 3 jobs give ~10% more total throughput than 2
(tokenizer epoch 127 s vs 93 s per job) but each job runs ~35-40% slower; three pretrains use ~8 of 12 GB GPU memory.

## Commands

```bash
# Compile raw datasets into per-subject .npz caches (bandpass + resample baked in; verification runs after;
# --dataset NAME narrows it, --verify-only / --deep for checks). See docs/agents/adding-a-dataset.md.
python cache_dataset.py --config configs/compile.json

# Pretrain: one run, masked phase only since 2026-10-21 (tokenizer_epochs 0; the unmasked tokenizer phase of docs/notes/decisions/0013-fuse-tokenizer-and-pretrain-into-one-run.md
# is still available with tokenizer_epochs > 0)
python train_pretrain.py --config configs/runs/<backbone>/pretrain.json

# Finetune a head on the frozen backbone (atom-code cache built on first use by cache_feature.py)
python train_finetune.py --config configs/runs/<backbone>/finetune/<head>/<cell>.json

# From-scratch baseline (model/EEGNet/, settings configs/EEGNet/settings.json, Compass-checked) on one cell, same
# splits and group_eval.json as a Choir cell -> output/EEGNet/finetune/compass/<dataset>_<mode>_seed<k>/
python train_baseline.py --model EEGNet --dataset BNCI2014004 --protocol mi_fewshot

# Any config value can be overridden (dotted path, JSON value, repeatable; artifacts/config.json records it)
python train_finetune.py --config <cfg> --set training_params.finetune.learning_rate=0.003

# Experiments: a sweep file (base config + cases x grid, optional "backbones") -> queue plan; run_queue runs it
# resumably (state in output/queue/<plan>/: .done/.failed/.log per job; plan lines 'job <name> :: <cmd>' / 'wait')
python -m tools.misc.sweep configs/Choir/sweeps/<sweep>.json > output/queue/<plan>.plan
python -m tools.misc.run_queue output/queue/<plan>.plan --max-parallel 2 --threads 8

# Analysis: one file per analysis under panels/<stage>/ (compute the numbers, then draw the figures from them; failures don't stop the
# other panels; presets are tagged in each panel's PRESETS). Pretrain = one backbone -> numbers in
# output/Choir/<backbone>/pretrain/analysis/, figures in docs/figures/runs/<recipe>_analysis/s<k>/pretrain/ for a seed run <recipe>_s<k> (else docs/figures/runs/<backbone>/pretrain/; `panels/core/context.py` backbone_figures, since 2026-11-18) (standard: backbone_eval,
# attention_range, slot_labels, snapshot,
# training_dashboard, (denoiser_ica is on request: ICA / ICLabel-defined noise on TUAR, TUEV and PhysionetMI windows, needs the three loso impute64 cells (the atom removals read each tune's class on the recording's own windows; the slot_labels panel is the stability check of those classes)); quick: attention_range; (the tune_templates and tune_duplicates panels, both on the slot priors coef0, were removed 2026-11-14: the prior keeps its random start and is not the slot's wave; slots are compared on their real waves by slot_waves + the group tune_seed_match); on request: the representation panels (layer_probe, raw_probe, fm_probe, artifact_probe, montage_robustness, representation,
# temporal_ablation), mask_response, band_error, slot_waves, the denoiser_* panels, task_filter_*; (removed 2026-11-17 as outside the analysis story:
# tune_distribution, tune_usage, tune_vs_raw, ridge_probe (= layer_probe's block8), coord_robustness, long_context, profile, denoiser_ica_bands,
# denoiser_ica_inject_task, and the group panels long_context, denoiser_ica_bands, denoiser_ica_inject_task, denoiser_scorecard, report); finetune: tune_maps,
# probe_maps, class_snapshots, seed_equivalence, training_dashboard). Judge each change by its own mechanism metric, not finetuning
# (ADR 0020). `--redraw` draws again from the saved numbers; `--panel <name> --help` shows a panel's own options. Writing a panel:
# docs/agents/adding-a-panel.md.
python analyze.py list                                                  # every panel, its presets and one-line description
python analyze.py check                                                 # every panel imports, flags consistent (no data; run after editing a panel)
python analyze.py pretrain --run <backbone> [--preset quick] [--panel <name> ...] [--redraw]
# Group = several backbones compared in one folder -> numbers in output/Choir/<common name of the backbones>_analysis/ (--out overrides), figures in docs/figures/runs/<that folder's name>/. A group name is <recipe>_s<seed> (s1, small_s2) or a bare s1;
# the recipe is the name without the seed, so one run can hold a recipe's seeds (choir_tiny_v4flat_onephase_analysis) or several recipes (mean +- SE over each recipe's seeds).
# The stage was called `finetune` until 2026-10-27 (that name still works). Standard panels: summary, tune_seed_match (all seed pairs; skipped with one group), and from the numbers the pretrain panels saved under each backbone: mask_response (masked MSE per test mask beside its model-free reference, subplot a, and the table mask_response.md; the group backbone_eval panel was removed 2026-11-14 as a duplicate of subplot a), slot_labels
# (ICLabel classes per seed and their agreement across seeds), denoiser_ica (noise = the ICA components ICLabel calls artifacts; noise left, brain kept, RRMSE / CC against the brain-only signal; raw and ICLabel are the grounding rows)
# on request: gradient_correlation, subspace_affinity, pretrain_alignment. The denoiser_ica group panel needs the pretrain panel denoiser_ica run on every backbone first (2026-11-07 restart: the earlier TUAR band / annotation panels, the synthetic-noise panel, noise_classify and asr_cutoff were deleted).
# Figures that describe one backbone are in its seed subfolder of the recipe's group folder (docs/figures/runs/<recipe>_analysis/s<k>/); figures that compare backbones or seeds live in docs/figures/runs/<name>_analysis/ (subfolders denoise/, reconstruction/); the findings figures a report cites that belong to no run (ica_def) are in docs/figures/analysis/; the paper's figures are in docs/paper/figures/. The denoiser_ica and ica_components pretrain panels save numbers only (group panels draw).
python analyze.py group --group base=<backbone> --group X=<backbone> --ref base [--head frozen_learned] [--panel <name> ...]
# Cross-task gradient panels (on request, per backbone; EEG-FM-Bench Figs. 3, 4, 8): backbone gradients of each finetune cell's trained head, shared probe cached as gradient_probe_<group>.npz
python analyze.py group --group base=<backbone> --head <head> --panel gradient_correlation --panel subspace_affinity --panel pretrain_alignment [--cells <cell> ...]
python -m panels.group.summary 'output/Choir/<backbone>/finetune/<head>/*' [--ref <backbone>:<head>] [--rank N]   # standalone table
# Task filter panels (task_filter_build / _filter / _eval / _panel / _compare, on request): the task-filter skill, .claude/skills/task-filter/SKILL.md

```

No test suite: modules carry runnable self-checks (e.g. `head.feature_head._selfcheck_head_modules()`), and
validation runs during training. Refactors here are verified by reproducing recorded results bit-identically.

### Long-running jobs: always monitor exit and errors

Past failures: a watcher waiting on a log line that never came sat silent for 7 h and blocked the step
chained behind it; a finished queue went unreported for 40 min.
- Launch so the exit is noticed: an agent uses the tool's background mode (exit notification), not a detached
  `nohup ... &`. If detaching is unavoidable, add a background watcher on the PID.
- Wait on a process exiting (`while kill -0 $PID`) or a file existing, never on a specific log line.
- Every job records its exit code; a chained step checks the previous step's status.
- Report a job's end right away (success, or failure + last error lines). On a status check, list anything
  that died or went quiet.
- Once a queue has finished and its outcome is reported, delete its state (`output/queue/<plan>/`, `.plan`,
  `.log`): results live in each run's own output dir. Keep it only while a job failed and needs a rerun.

## Configs

Configs are grouped by owner: shared ones at the top of `configs/`, model-specific ones in `configs/<Model>/`.
`configs/Choir/pretrain.template.json` / `configs/Choir/finetune.template.json` are starting points, never
run directly: copy to `configs/runs/<backbone>/pretrain.json` and `configs/runs/<backbone>/finetune/<head>/<cell>.json`
(a run config is one complete JSON file: copy a template, edit it).
`configs/runs/` is gitignored; every run's effective config is saved in its `artifacts/config.json`.
The corpus list is the same for every size (generated by `tools/misc/build_pretrain_corpus.py`: 45 datasets, 7,063 subjects, 208.9 h (TUEG added 2026-11-20 as a unit of the rest / clinical group, 1000 subjects x 50 s, 13.9 h; the backbones up to choir_abl_band_s1-3 were trained without it; Inria_Train / Inria_Test dropped 2026-11-11: a 100 Hz Nyquist component, 85% of the corpus energy at the 99 Hz bin from 1.5% of the windows); group share = mean of the target and the
sqrt(subjects) share, cohort hours ~ unique subjects^0.75, equal time per subject inside a dataset through
`dataset_params.pretrain.<ds>.max_windows_per_subject`, a dataset over 1,000 subjects keeps a seeded pick of 1,000); the size is one
setting, `preprocess_params.window_fraction`: tiny 0.05 / small 0.2 / medium 0.5 / large 1.0 (the template's value)
of every subject's windows, nested at one `window_fraction_seed`. Set it in the run config or with `--set`.
Shared: `configs/compile.json` (compile params + dataset list), `configs/montages.json` (canonical and
sub-montages), `configs/finetune_protocols.json` (evaluation splits per protocol, every model). Choir:
`configs/Choir/` (templates, `protocol_heads.json` = its head and optimiser per protocol, `sweeps/`). EEGNet:
`configs/EEGNet/settings.json`. See `configs/README.md`.

Key fields (templates show defaults):
- `model_params.Choir.pretrain`: `patch_len`, `embed_dim`, `enc_depth`, (the encoder is `enc_depth` blocks at full patch
  resolution; pooling of the patch axis, its upsampling and the gated skips -- `blocks_per_stage` -- were removed
  2026-10-13: the user adopted the flat encoder on one seed, masked MSE -4.3%, docs/notes/cards/2026-10-12-no-pooling.md; the
  pooled backbones, up to `choir_tiny_v4tr2`, can no longer be rebuilt, their results stay in their output dirs),
  (the skip drop-path `skip_drop` was removed 2026-10-12: without it masked MSE fell 12% and no downstream cell lost
  over 3 seeds, docs/notes/cards/2026-10-11-skip-drop.md; a `skip_drop` key in an old build_config is ignored),
  (time position: FoPE on every block's temporal attention since 2026-10-07 -- it replaced the learned
  absolute time table and the `temporal_bias` lag bias; `temporal_position` `fope` (default) / `fope_alibi` / `alibi` adds or swaps in a
  learned per-head ALiBi distance penalty, tested 2026-11-16 on one seed and not adopted: early blocks local, long inputs better, time holes
  and probes level, ALiBi alone +5 to +15% on short holes (docs/notes/cards/2026-11-16-alibi-time-position.md); checkpoints from before, v2 / v3, can no longer be rebuilt,
  their results stay in their output dirs; `time_idx` is still passed but unused by Choir; block order is sequential,
  temporal -> spatial -> FFN: parallel attention was screened and rejected 2026-10-07),
  `spatial_heads`, `moe_ffn`, `tune_bank` (`n_tunes`, `hidden_width`), `loss` (the nested reconstruction loss, the only one since 2026-10-17:
  per patch, the error of the strongest 3 / 6 / 12 / 32 tunes weighted 1/8, 1/8, 1/4, 1/2 -- `nested_sizes` /
  `nested_weights`; it replaced the MP loss, removed with `mp_weight`, docs/notes/decisions/0018-nested-reconstruction-loss.md; spectral whitening of the error
  was tested and removed 2026-10-18; `band_weight` (templates 2026-11-13 to 2026-12-02, off when the key is missing; template off since 2026-12-02, user: back to plain masked MSE inside the nested loss; the current backbones were trained with it): before squaring, each patch's
  error is filtered in the bank's DCT basis (index m = m Hz, patch 100 at 200 Hz only, asserted) so the squared error at m counts
  w_m = m / 13 from 13 to 45 Hz (up to 3.4) and 1 elsewhere; fixed weights, not the batch spectrum, and not above 45 Hz so line noise
  is not boosted; one seed: unmasked beta error 0.193 -> 0.128, gamma 0.691 -> 0.639, masked MSE -3.1..+0.2% on the six
  standard masks (2-patch time hole +3.4%), docs/notes/cards/2026-11-13-beta-reconstruction.md), `spatial_embedding` (true: Fourier electrode-coordinate
  embedding + per-block directional relative spatial bias; false: neither -- the spatial ablation).
  (no norm in front of the temporal / spatial / FFN sub-layers since 2026-11-04, the only design: 32 LayerNorms instead of 56; masked MSE within -0.5..+1.3% of the same backbone with them and loso level over 5 cells, 67.6 vs 67.7, one seed; the post-sub-layer norms and the block-end norm stay; the `pre_norm` switch was removed, a config with `pre_norm: true` raises and a checkpoint with pre-norms no longer loads).
- The bank (the only one since 2026-11-04, `model/Choir/source_bank.py`, `tune_bank.n_tunes` = K slots, `hidden_width`): K waves shared by all channels of a patch, each channel only scaling every wave (one signed gain `a` per channel and slot, no phase pair: amp is `[G, C, K]`; the `[..., 2]` layout with b = 0 was removed 2026-11-10, bit-identical forward, strengths and head features; feature caches and finetune heads from before cannot be reloaded), waves = per-slot prior + a network of the channel-pooled z in `patch_len` cosine basis functions; the amplitude network reads the channel's normalised z and the pooled z, no raw patch-rms factor (variant C of docs/notes/cards/2026-11-02-source-design-variants.md; the k24 rms factor, `amp_raw`, `rms_in`, the tune dictionary `TuneBank` and the earlier source setups were removed; their backbones, `choir_*` and `choir_tiny_src_*`, can no longer be rebuilt, results stay in their output dirs; a config with `source.use_rms|amp_raw|rms_in` set to a non-default value raises). Masked MSE 5 to 12% below the tune dictionary on dense masks and hidden channels, probe level with it; the slots are band filters with a front-back scalp gradient, not ICA-like sources (docs/notes/reports/2026-10-31-source-decomposition-report.md). Downstream judging: loso with the filter head (`tune_power` + `signed_window`), not the dense ridge probe.
- `preprocess_params`: `canonical_channels` (a `montages.json` name or a list; every EEG channel
  of the dataset is kept, non-10-10 ones in free slots, > 64 channels reduced to the 64 sites, coordinates = MNE's
  template position for the channel name -- docs/notes/decisions/0023-real-channel-coordinates.md; the 10-10-only `grid` layout and the datasets' own
  `recorded` positions were removed 2026-10-07), `window_length`,
  `window_min_real`, `window_fraction`, `patch_length` 50, `patch_stride` 25 (50% overlap), `sample_freq` 200,
  `bandpass_filter` (with `notch`: a list of line frequencies notched at compile time, iirnotch Q 30, cache suffix `_n50-60`; `configs/compile.json`
  notches 50 and 60 Hz since 2026-12-09, user: every cache built from then on is notched; the templates add the key once those caches exist; no key = the
  old un-notched caches, which every current backbone uses), `normalization` (`trial`: one mean / std per window; `recording`: one mean / std per subject file over its real channels, dead
  electrodes left out; the templates' value since 2026-12-02, user; a missing key = `trial`, every backbone before; the backbone's own value is saved in its
  build_config and the finetune feature cache follows it, a mismatching run config raises; the analysis panels still z-score each window and refuse a
  `recording` backbone until adapted; the 2026-11-28 one-seed test, card 2026-11-27-window-slots, found `recording` worse at 10 epochs), and `mask` (`IO/masking.py`): `masking_strategy` `mixture` (one
  MaskMode per window -- channel_cluster / random_channel / time_block / random_token -- on a shared ratio
  ramp; the default) or `random` (the masking baseline); masks redrawn every masked epoch; `time_run` 2: `random_token`
  masks runs of 2 patches per channel (a lone patch leaks through the overlap; 2 hide 0.25 s fully; 3 before 2026-10-13); `time_block` one hole of 3-4 patches
  (`max_ratio` 0.2, `run_patches` [3, 4], `max_blocks` 1; templates since 2026-11-17, the user's choice as the more logical mask: one seed,
  short-hole MSE -1.4..0%, long time block +3.2%, other masks 0..-1.8%, probes level, docs/notes/cards/2026-11-16-short-time-blocks.md;
  before: `max_blocks` 2, 1-2 holes of >= 3 patches splitting a ratio up to 0.4, backbones up to `choir_abl_band_original_s1-3`, archived 2026-11-18; the current backbones are `choir_abl_band_s1-3`); cap filling (mask mode `montage`, decided 2026-11-11 in
  docs/notes/cards/2026-11-11-ablation-plan.md: a sparse visible set from a named montage, a random 3-22 channel subset or another
  dataset's cap, 1/3 each, every other channel a target; probability 0 until epoch 20, 0.10 from epoch 30, paid by random
  channels and clusters, 0.30 each at the end) replaced the `subsample` step (channels removed down to a sub-montage as padding);
  the template only got it on 2026-12-11 (commit ede4636 had left it out), so the tiny runs of 2026-12-09..11 (`choir_tiny_notch*`,
  `split_tiny_*`) trained with subsampling, `choir_tiny_notchfill_s1` is A with cap filling. Cap filling is the standard (user 2026-12-11): the
  subsampling code is deleted (masks bit-identical without it), and train_pretrain.py refuses `mask.subsample.enabled: true`; old saved configs
  still load for analysis (the key is ignored). Draw probabilities of the four masking methods (adopted
  2026-10-13 on 3 flat seeds, docs/notes/cards/2026-10-12-token-runs-plus-time-block.md: token-run MSE -18%, channel masks -2%,
  time holes +1 to +4%, loso level): channel cluster 0.35, random channels 0.35, token runs (`random_token`) 0.20, time
  blocks 0.10; maximum ratios 0.3 / 0.3 / 0.4 (token runs) / 0.2 (time blocks; 0.4 before 2026-11-17). Before: time blocks 0.30 and no token runs (cluster ratio 0.2
  before 2026-10-06). Channel modes take `exact` (templates since 2026-10-15): the count is rounded down, and the
  cluster stops at it (it used to overshoot, up to 68% of BCI-22 at ratio 0.3) and applies only when it can hide >= 2
  channels (floor(ratio x C) >= 2). Mode
  `montage` (MontageMask; first card 2026-10-15-sparse-montage-mask, closed unevaluated; it is the cap filling above): channels outside a sparse
  montage hidden as targets.
- `training_params.pretrain`: `model_name`, `output_path`, `epochs`, `tokenizer_epochs` (0 = one phase, adopted 2026-10-21 on 3 small seeds: masked MSE
  level, finetune level, 30-45 Hz coding worse, docs/notes/cards/2026-10-19-one-phase.md; the mask ramp is 20 epochs, cap filling from epoch 21), `freeze_tunes`,
  `warmup_epochs`, `batch_size`, LR fields, `train_val_split`, `seed`.
- `model_params.Choir.finetune` (the head, validated at build): `features` = a list of `{"type": <entry>,
  <per-entry keys>}`; entries are classes in `model/Choir/head/entries.py`'s `ENTRY_TYPES` (`tune_power`, `signed_window`, `signed_a`,
  `latent_signed`, and the raw-input baseline `raw_band` / `raw_signal`; `tune_band` / `evoked` / `phase_advance` /
  `latent_power` removed 2026-10-07) -- a new
  head feature is one class + one registry line. Every entry has its own spatial filter. Per-entry keys
  (`spatial_k`, `time_pool`, `time_rank`, `window`, `tune_rank`, `latent_proj`) may also be set
  at the top level as defaults; plus `dropout`. Defaults: `_HEAD_DEFAULTS`.
- `training_params.finetune`: `pretrained_checkpoint`, `protocol` (a `configs/finetune_protocols.json` split + its `configs/Choir/protocol_heads.json` head:
  mi_loso / mi_fewshot / p300_loso / p300_fewshot, tuned on DEV sets BNCI2015001 / BNCI2014009 only; each sets
  the combined head; applied over the merged config, so a head in the run config is overridden -- `--set` still wins), `split` = `{"type": ...}` from `train_finetune.py`'s `SPLITS`:
  `loso`, `subject_kfold` (`n_folds`), `eval_subjects`, `kfold`, `blocked_kfold`, `fewshot` (`train_fraction`,
  EEG-FM-Compass calibration); all take `sessions` and `seed`, per-subject types also `purge` (P300 overlap);
  unknown keys are rejected. Plus LR fields, `epochs`, `class_weight` (`balanced`), `batch_size`, `seed`.
  `fit`: `sgd` (default) or `closed_form` (`model/Choir/head/closed_form.py`, no SGD). Few-shot always uses the closed-form
  structured head: the all-atom head's own factors (spatial filter x tune weights x time course) set in closed
  form, one head for every paradigm, signed half at full time resolution (the protocols set it;
  docs/notes/reports/2026-10-06-structured-fewshot-head-report.md); since 2026-10-15 both halves use the Fisher score and full time
  rank (`power_score` / `signed_score` `fisher`, `time_rank` / `signed_time_rank` `full`; DEV +4.6, Nakanishi2015
  few-shot 86.3 -> 96.7; docs/notes/reports/2026-10-15-closed-form-unified-report.md). (The per-paradigm CSP / xDAWN / TRCA heads it replaced were removed 2026-10-07.)
  Loso uses SGD (closed-form loses there). SSVEP DEV sets: Kalunga2016 (not phase-locked), Wang2016_dev (phase-locked,
  in the pretraining corpus as unlabelled windows).

## Denoiser (current state)

No model-based denoiser is adopted (2026-11-24, user: blink map, refill + ICLabel and refill + ICLabel no eye removed from the code and
the saved numbers; none meets the standard on the full evaluation). Model methods (`panels/shared/methods.py`): `refill surprise`
(tokens the backbone predicts badly are masked and refilled, 3 surprise passes; safe but removes little and no eye), and since 2026-12-01 the
token detector of card docs/notes/cards/2026-11-30-token-gate.md (`panels/shared/token_gate.py`, `<backbone>/pretrain/analysis/token_gate.pt`, trained on
ICA / ICLabel-labelled and injected noise with protected clinical windows): `refill + detector recon` (the tune reconstruction of the refill output minus the predicted per-channel noise gains x waves, the residual dropped) and `refill + detector remove` (raw minus the noise gains x waves and a share of the residual). Adopted detector since 2026-12-01: the tune-map branch (each tune's 64-channel gain map, attention over the patch's tunes), 12000 steps (`token_gate.pt`; the first gamma net is `token_gate_old.pt`), strengths remove (0.75, 1.0), recon 0.5 from its own validation selection. Injection 5 dB: remove 0.76 kept / 0.30 left (muscle EDN 0.39), recon 0.78 / 0.37 (eye 0.51); annotation: remove under ICLabel on every clinical group, recon over it on spike / sharp wave (0.097 vs 0.043); report docs/notes/reports/2026-12-01-token-gate-progress.md. The denoise panels need `QTOME_LAYOUT_FROM=output/Choir/choir_abl_band_s1` on the ctrl backbone (no loso cells). The refill + one gate methods were removed 2026-12-01 (user). The denoise panels run raw, ICLabel, ASR 5,
the model methods and the two deep-learning denoisers (DeepSeparator, 1D-ResCNN). Injection (2026-11-22): measured eye, measured muscle (TUAR maps), textbook electrode pop, line without its common mode, EEGdenoiseNet
EOG / EMG (random-removed and the `notch 50/60` row dropped 2026-11-24, user); `--inj-kinds` reruns one kind. Annotation panel: clean 1 s segments of the denoised windows, a pooled-feature logistic
detector (TUAR all types AUC 0.81; TUEV eye + artf since 2026-11-24, AUC 0.61: the artf label is mixed), 16 recordings chosen for coverage. ICA panel: fresh ICA only, a power row and an
ICLabel-probability row. Report: docs/notes/reports/2026-11-21-denoiser-report.md (summary) and the four 2026-11-24-denoise-*-report notes (tables);
cards 2026-11-20-eye-injection, 2026-11-22-muscle-injection.

## Who owns what

| Owner | Code | Configs |
|---|---|---|
| shared (every model) | `cache_dataset.py`, `datas/`, `IO/` (incl. `IO/splits.py`: protocol splits, `make_runs`), `train_pretrain.py` (dispatches through `model/factory.py`'s plugin registry), `model/base_*.py`, `model/factory.py`, `IO/config.py`, `tools/misc/` | `compile.json`, `montages.json`, `finetune_protocols.json` |
| Choir | `model/Choir/` (incl. `finetune/`: head sources, protocol, fit, atom cache), `train_finetune.py` + `cache_feature.py` (entry points), `analyze.py` + `panels/` (every analysis and figure, incl. the task filter) | `configs/Choir/` |
| from-scratch baselines | `model/EEGNet/`, `train_baseline.py` | `configs/EEGNet/` |

A new pretrained backbone follows `docs/agents/adding-a-model.md` (plugin); a new from-scratch baseline is
`model/<Name>/<Name>.py` + a line in `train_baseline.py`'s `BASELINES` + `configs/<Name>/settings.json`.

## Split (style-split model, the current direction)

`model/Split/plugin.py` (model_type Split; placeholder name kept through redesigns, runs `split_v<k>_<size>_s<seed>`): Choir's encoder on a
whitened, spectrally flattened input (`normalization: trial_visspec2raw`), a style encoder on the recording's per-channel level / spectrum and
channel correlation, a style mixer, raw target. Base since 2026-12-12 (user): **v6** `split_v6_tiny_s1` = v5 (`style.decoder: linear`: FiLM of the style on z, one Linear per token, plain MSE, `band_weight` off; the code default `bank` only rebuilds v2 / v3; card docs/notes/cards/2026-12-11-simple-decoder.md) with cepstral mean normalisation in place of the 8-band step (`normalization: trial_viscmn2raw`, finetune `trial_eacmn`; per recording after whitening: log power on 1 Hz bins from the stored `<file>.xspec.npz` minus the dataset's reference `cache_stats/cmnref_<suffix>.npz`, level unbounded, shape lifted to 34 DCT coefficients over 1-95 Hz and clipped to [1/4, 4]; `IO/dataset.py` cmn_gain; pretraining files under 60 s dropped, `preprocess_params.min_recording_seconds`), card docs/notes/cards/2026-12-12-split-v6-cmn.md: loso +2.1 over v5, but z holds as much of the recording as v5's. Base since 2026-12-13 (user): **v10** `split_v10_tiny_s1` = v8 with `loss.unmasked_weight` 1.0 (visible tokens weigh as masked ones), card docs/notes/cards/2026-12-12-split-v10-equal-weight.md: z style leakage 0.264 -> 0.184, unmasked MSE -33%, masked MSE level, loso 74.7 vs 75.1; removing the patch overlap as well (v9) cleaned the split further but cost 2.5 loso points, not adopted. Before: v8 (2026-12-12 evening): **v8** `split_v8_tiny_s1` = v6 with the style input matched to the CMN step (`preprocess_params.style_cmn: true`, `style.n_style: 46`: the 11 v5 features plus `IO/dataset.py cmn_style`, the CMN deviation's level and 34 DCT shape coefficients of the whitened channels), card docs/notes/cards/2026-12-12-split-v8-cmn-style.md: swap ratio 1.254 -> 1.374, z style leakage 0.289 -> 0.264, masked MSE -4..-5%, loso level (75.1 vs 75.4). An adversarial recording head on z (v7, card docs/notes/cards/2026-12-12-split-v7-adversary.md) was rejected: the adversary never read the recording and reconstruction lost 8-10%. Subject in z is measured with `docs/files/2026-12-12-split-metrics/condition2.py` (dataset share, recording share inside a dataset, leave-one-out recording 1-NN): the old single subject share was mostly the dataset. then a style-guided diffusion decoder (draft in docs/files/2026-12-11-diffusion-draft/).

## Architecture

**Choir**: an EEG tokenizer. A TSA encoder feeds the SourceBank (K = 32 tunes active at every patch: waves shared
by all channels, each channel scaling every wave with its own amplitude), trained by
masked reconstruction (nested loss: tunes ranked per patch by strength, docs/notes/decisions/0018-nested-reconstruction-loss.md). Routed (top-k) tunes were removed (docs/notes/decisions/0022-routed-stamps-removed.md; code on the `routed-stamps`
branch). The default downstream head reads only the tunes: tune power (`tune_power`, induced band power: MI) and the
signed tune gains (phase-locked / P300): in loso `signed_window` since 2026-11-17 (built like `tune_power`: spatial filter 8, one
softmax time window per tune with rank 8, no square / log, so both branches read as tune x time maps; it replaced `signed_a`'s tune mix
to 4 + 8 shared signed time filters at -0.9 points loso on 3 seeds, the user's choice, docs/notes/cards/2026-11-17-signed-window-head.md;
few-shot keeps `signed_a`, the closed-form head is built on it). The stronger head swaps the signed half for the signed encoder
output z (`latent_signed`, PCA): level on loso, better on MI few-shot (BNCI2014004 +3.5)
(docs/notes/reports/2026-10-02-head-ablation-report.md, docs/notes/reports/2026-09-29-combined-head-report.md). Plugged in via `model/Choir/plugin.py` (`model/factory.py`
`MODEL_REGISTRY`, docs/notes/decisions/0004-model-plugin-base-classes.md).

```
datas/<split>/<Name>/loader.py  compile time only; MOABB datasets have none (metadata's moabb block -> IO/loader.py's MoabbLoader)
 └ cache_dataset.py    bandpass + resample each CONTINUOUS recording (BaseSubjectLoader._filter_run),
 │                     then cut epochs (event-anchored [event-1 s, event+4 s) for pretraining; the reported finetune
 │                     sets use EEG-FM-Compass post-event windows via metadata moabb.onset_window/window, or fixed windows); drops
 │                     flat-line dropout windows -> datas/<split>/<Name>/cache/*.npz. BETA_3s/4s ship
 │                     pre-epoched and are filtered per epoch.
 └ IO/dataset.py       EEGDataset maps channels onto the 64 slots (non-canonical channels in free slots; missing -> zero
 │                     padding, valid_channels marks real ones), normalises per trial; PretrainDataset cuts
 │                     windows -> patches and draws masks (IO/wrappers.py); MontageBatchSampler makes one-montage batches
 └ train_pretrain.py   masked phase from epoch 1 (tokenizer_epochs > 0 first adds the old unmasked, temporal-only phase)
                       (spatial attention + coordinate embedding on, mask curriculum starts)
```

- `model/EEGNet/EEGNet.py`: the EEGNet baseline (Compass's architecture), trained from scratch by `train_baseline.py`;
  not a plugin (no backbone). Finetune caches store volts: raw-input baselines multiply by 1e6.
- `factory.py`: a pretrain checkpoint stores its `build_config`; `build_from_checkpoint` rebuilds a trained
  backbone from it, never from the editable run config.
- `train_pretrain.py`: subject split by `IO/splits.py`'s `split_pretrain_subjects` -- person-disjoint per
  cohort (`metadata.json` `data_metadata.cohort`) and independent of dataset order; a subject's near-flat
  channels (std < 0.10 x median, dead electrodes / the recording reference) are treated as padding.

**Sparsity budget:** each active tune gives one free scalar per channel (two before the a-only refactor of 2026-11-10), so keep
`n_tunes < patch_len` with margin. Template: 32 tunes since 2026-11-11, nested sizes 3 / 6 / 12 / 32 (24 tunes 2026-10-09 to 2026-11-10). Tiny one-seed sweep of 16 / 24 / 32 / 48 / 64
(sweep run with nested sizes scaled to K): beta residual of the strongest 24 slots 0.46 -> 0.37 -> 0.34 -> 0.30 (C <= 22), masked MSE 0.352 -> 0.337 -> 0.345 -> 0.334 for 24 / 32 / 48 / 64; +7% parameters and no step-time change from 24 to 32; the remaining beta gap is in the waves,
not the slot count. Past the ceiling the active slots fit any patch regardless of the templates and it stops being sparse coding
(measured in the old two-scalar layout at DOF 56 > 50: recon MSE ~0 on every dataset, kurtosis 6.7 -> 1.2).
docs/notes/decisions/0011-matching-pursuit-residual-loss.md.

## Outputs

Each model has its own output folder: a run writes to `output/<model_type>/<training_params.<mode>.output_path>`
(default `<model_name>/pretrain` for pretrain; `model_type` defaults to Choir; `IO/config.py` CHOIR_OUTPUT). EEGNet:
`output/EEGNet/finetune/compass/<dataset>_<mode>_seed<k>/`.
Per Choir backbone: `output/Choir/<backbone>/pretrain/` (`checkpoint/last.pth` -- prefer it over `best.pth`, which locks
onto an easy epoch of the mask curriculum; `artifacts/config.json`, `artifacts/history.json` (per-epoch curves + `epochs`: lr, seconds, phase, mask curriculum),
`artifacts/run_info.json` (code version, host, GPU, sizes, status), `artifacts/epoch_snapshots.npz` (atom templates per epoch),
`checkpoint/epoch_<n>.pth` every `training_params.pretrain.checkpoint_every` epochs (default 10);
`analysis/` numbers and tables; `feature_cache/` -- regenerable, keyed by checkpoint, build_config, code hash and data
fingerprint) and `output/Choir/<backbone>/finetune/<head>/<cell>/` (`artifacts/group_eval.json`: per-subject `tail` = mean
of the last 10 epochs' balanced accuracy, `last`, kappa; `finetune/run_<fold>/` = `head.pth`, `history.json` (curves, lr, per-subject bal. acc. and kappa every epoch), `predictions.npz`
(eval trial indices, labels, last-epoch logits)). Runs store
logs, numbers and checkpoints only: **every figure lives in the vault, `docs/figures/runs/<recipe>_analysis/s<k>/` for a seed run (`docs/figures/runs/<backbone>/` otherwise)** (`pretrain/` = the
pretrain panels, incl. `training_dashboard.png`, `snapshot/`; `filter/` = the task-filter panels; `finetune/<head>/<cell>/<fold>_training_dashboard.png`),
drawn afterwards from the stored numbers by the analysis panels (`--panel training_dashboard`, `--panel snapshot`);
training draws nothing. `output/Choir/<name>_analysis/` (name = what the backbones' names share, e.g. `choir_small_v4flat_onephase_analysis`) holds the numbers and tables of the multi-backbone analysis (regenerable); its figures are in `docs/figures/runs/<name>_analysis/`,
`output/queue/` queue state; superseded experiments are archived on the Expansion drive, `/run/media/mamechin/Expansion/iansaididontcare/CNElab/cnelab_model_trainer/qtome/output/Qtome/archive/<date>_<topic>/` (the local `output/Choir/archive/` was moved there 2026-11-23). Once a result is final, write it up
in `docs/notes/` as a report (template `docs/_templates/report.md`, index `docs/notes/guides/reports-index.md`; copy the tables and
pipeline scripts it cites to `docs/files/<report>/`) and delete the generated `*_analysis/` and queue folders.

## Data

`datas/<split>/<name>/metadata.json`: `data_metadata` (`acquisition.sample_frequency`, 1-indexed `channels`
with labels and, where the dataset ships them, its own positions -- polar `coordinates` with
`polar_equator_radius`, or `xyz`; per-subject `channel_xyz` in `data_structure` -- not read by training (template positions only);
`event_onset_seconds`, `moabb` class/kwargs/window, optional `cohort`) and
`data_structure` (per-subject files or `moabb_subject`). `datas/DATASETS.md` lists every dataset; regenerate
with `python -m tools.misc.dataset_inventory`. Read `docs/agents/finetune-evaluation.md` before reporting finetune numbers.

## Agent docs

- Issues: GitHub Issues (IanHuangOwO/Qtome) via `gh`; labels `needs-triage` / `needs-info` /
  `ready-for-agent` / `ready-for-human` / `wontfix` -- `docs/agents/issue-tracker.md`, `triage-labels.md`.
- Every analysis figure, what it shows and how to read it: `docs/notes/analysis-overview.md`; how its numbers are made (data, steps, chance level, how it can mislead): the detail note of its figure folder, `docs/notes/methods/methods-<folder>.md`; update it with the panel.
- Adding a dataset / model / montage / panel: `docs/agents/adding-a-*.md`. Raw downloads (NEMAR / MOABB, resumable,
  checksummed): `python -m tools.misc.fetch_datasets`. `panels/` = every analysis and
  figure (one file each, run by `analyze.py`, `docs/agents/adding-a-panel.md`); `tools/misc/` = pipeline utilities run directly.
- `.reshape(`/`.view(` silently scrambles data when it merges non-adjacent axes (it has hit training data
  three times): check any new one against `docs/agents/reshape-pitfalls.md`.
