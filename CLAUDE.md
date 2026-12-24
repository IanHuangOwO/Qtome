# CLAUDE.md

Guidance for Claude Code in this repository. Canonical terms: `CONTEXT.md`. Design history is the Obsidian vault `docs/`:
`docs/notes/<cards|reports|decisions|paper>/` (cards = pre-registered experiments and plans, reports = results, decisions = the old ADRs; frontmatter + `[[wikilinks]]`),
`docs/figures/` (every figure the panels draw), `docs/files/<note>/` (scripts and tables a note cites), `docs/Home.md` (generated index). The vault is not tracked in git
(`docs/` is gitignored), and neither are `configs/runs/` and `output/`: they have no git copy.
How to write a note (templates in `docs/_templates/`, rebuild the index with `python -m tools.misc.doc_index`): `docs/agents/writing-notes.md`.
No new decision note (ADR) since 2026-10-07: an experiment's verdict goes in its card, the current state in this file. The paper draft is `docs/paper/` (LaTeX).

**Model:** **Split** is the only model (placeholder name, runs `split_v<k>_<size>_s<seed>`), in `model/Split/`. Its predecessor Choir decoded with a bank
of 32 shared waves ("tunes"); its code is in git up to `feb7414` and its backbones are on the Expansion drive
(`.../qtome/output/Qtome/archive/2026-12-14_choir-and-split-transition/`). Configs and head checkpoints written with `model_params.Choir` load as
`model_params.Split` (`IO/config.py` legacy_names); a checkpoint with model_type Choir no longer builds. The conda env, the repo folder, the GitHub
repo and the `QTOME_*` environment variables keep the name `qtome`.

## Environment

Run everything with the `qtome` conda env: `/home/mamechin/anaconda3/envs/qtome/bin/python` (torch, mne,
moabb). A bare `python` is `base`, which has no `mne`/`moabb`: coordinates silently fall back to flat polar
values from `metadata.json` and MOABB loaders fail. The machine is CPU-bound (20 cores, one 12 GB GPU):
cap threads (`--threads`, `training_params.<mode>.num_threads`). Parallel jobs: 3 for unattended (overnight) queues,
2 while the user is working (measured 2026-10-02: 3 jobs give ~10% more total throughput than 2, each ~35-40% slower).

## Commands

```bash
# Compile raw datasets into per-subject .npz caches (bandpass + notch + resample baked in; verification runs after;
# --dataset NAME narrows it, --verify-only / --deep for checks). See docs/agents/adding-a-dataset.md.
python cache_dataset.py --config configs/compile.json

# Pretrain the Split backbone (one run, masked phase only)
python train_pretrain.py --config configs/runs/<backbone>/pretrain.json

# Finetune a head on the frozen backbone (feature cache built on first use by cache_feature.py); the loso protocols set the z-filter head
python train_finetune.py --config configs/runs/<backbone>/finetune/<head>/<cell>.json


# From-scratch baseline (model/EEGNet/, settings configs/EEGNet/settings.json, Compass-checked) on one cell, same
# splits and group_eval.json as a Split cell -> output/EEGNet/finetune/compass/<dataset>_<mode>_seed<k>/
python train_baseline.py --model EEGNet --dataset BNCI2014004 --protocol mi_fewshot

# Any config value can be overridden (dotted path, JSON value, repeatable; artifacts/config.json records it)
python train_finetune.py --config <cfg> --set training_params.finetune.learning_rate=0.003

# Queues: a sweep file (base config + cases x grid, optional "backbones") -> queue plan; run_queue runs it
# resumably (state in output/queue/<plan>/: .done/.failed/.log per job; plan lines 'job <name> :: <cmd>' / 'wait')
python -m tools.misc.sweep <sweep>.json > output/queue/<plan>.plan
python -m tools.misc.run_queue output/queue/<plan>.plan --max-parallel 2 --threads 8

# Analysis: one file per analysis under panels/<stage>/ (compute the numbers, then draw from them; --redraw draws again from the saved numbers;
# `--panel <name> --help` shows a panel's own options). Writing a panel: docs/agents/adding-a-panel.md.
python analyze.py list
python analyze.py check                                                 # every panel imports, flags consistent (no data; run after editing a panel)
python analyze.py pretrain --run <backbone> [--panel <name> ...] [--redraw]
python analyze.py group --group base=<backbone> --group X=<backbone> --ref base [--head zfilter] [--panel <name> ...]
```

Panels (2026-12-14): pretrain `split_condition` (standard: how much of the recording stays in z -- dataset / recording variance share, recording
1-NN with its chance, style leakage R^2 against coordinates alone, swap ratio; the paper's Table 2; reproduces the v10 card exactly),
`fm_probe` / `raw_probe` (public FMs and raw features: the input-step table), `training_dashboard`; group `summary`, `training_dashboard`. Numbers in
`output/Split/<backbone>/pretrain/analysis/`, figures in `docs/figures/runs/...` (`panels/core/context.py` backbone_figures). Judge each change by its
own mechanism metric (split_condition, swap ratio, masked MSE), with loso as grounding (ADR 0020).

No test suite: modules carry runnable self-checks (`python -m model.Split.plugin`,
`python -m model.Split.head.closed_form`, `model.Split.head.feature_head._selfcheck_head_modules()`), and validation runs during training.
Refactors here are verified by reproducing recorded results bit-identically.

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
- Scripts that build feature caches in `tempfile` folders must remove them (`/tmp` is a 62 GB tmpfs with a quota; it filled on 2026-12-14).

## Configs

Shared ones at the top of `configs/`, model-specific ones in `configs/<Model>/`.
`configs/Split/pretrain.template.json` (= v10 at window_fraction 1.0, not the current base v20b) / `configs/Split/finetune.template.json` (the z-filter head) are starting points,
never run directly: copy to `configs/runs/<backbone>/pretrain.json` and `configs/runs/<backbone>/finetune/<head>/<cell>.json` (one complete JSON file).
`configs/runs/` is gitignored; every run's effective config is saved in its `artifacts/config.json`.
The corpus list is the same for every size (generated by `tools/misc/build_pretrain_corpus.py`: fixed list since 2026-12-23 (user), 42 datasets,
7,057 subjects, 210.1 h, recordings of at least 120 s; runs up to v19 used the 46-dataset list; card 2026-12-23-fixed-corpus; group share =
mean of the target and the sqrt(subjects) share, cohort hours ~ unique subjects^0.75, equal time per subject inside a dataset through
`dataset_params.pretrain.<ds>.max_windows_per_subject`, a dataset over 1,000 subjects keeps a seeded pick of 1,000); the size is one
setting, `preprocess_params.window_fraction`: tiny 0.05 / small 0.2 / medium 0.5 / large 1.0 of every subject's windows, nested at one `window_fraction_seed`.
Shared: `configs/compile.json` (compile params + dataset list; notches 50 and 60 Hz since 2026-12-09, cache suffix `_n50-60`), `configs/montages.json`
(canonical and sub-montages), `configs/finetune_protocols.json` (evaluation splits per protocol, every model). Split: `configs/Split/` (templates,
`protocol_heads.json` = its head and optimiser per protocol: every protocol, loso and few-shot, sets the z-filter head by SGD
with the loso settings since 2026-12-14 (user); the closed-form tune head is no longer a protocol head). EEGNet: `configs/EEGNet/settings.json`. See `configs/README.md`.

Key fields (templates show defaults):
- `model_params.Split.pretrain`: the encoder (`patch_len` 100, `patch_stride` 50, `embed_dim` 100, `enc_depth` 8, `spatial_heads` 5, `moe_ffn`,
  `spatial_embedding`, `temporal_position` fope), `tune_bank` (frozen and unused in training, only so the feature cache's amp path runs),
  `loss` (`unmasked_weight` 1.0 since v10, `band_weight` false: plain MSE), `style` (`d`, `d_s` 32, `heads`, `depth`, `n_style` 46, `decoder` linear
  (v10) | colour | maps (v17 / v18), `encoder` network (v10) | swap (v17 / v18) | raw | refs | xspec | xspec_film | xspec_dec | xspec_align | none;
  `model/Split/plugin.py` checks which pairs are valid).
- `preprocess_params`: `canonical_channels`, `window_length`, `patch_length` / `patch_stride`, `sample_freq` 200, `bandpass_filter` (with `notch`),
  `normalization` (`trial_viscmn2raw`: input whitened per recording and spectrally flattened by cepstral mean normalisation, target the trial
  z-scored raw window; finetune follows the backbone, `trial_eacmn`), `style_cmn` true, `min_recording_seconds` 120, `mask` (`IO/masking.py`:
  mixture of channel clusters 0.35, random channels 0.35, token runs 0.20 (runs of 2 patches), one 3-4 patch time block 0.10; channel modes `exact`;
  cap filling (mode `montage`) from epoch 21; `train_pretrain.py` refuses `mask.subsample.enabled: true`).
- `training_params.pretrain`: `model_type` Split, `model_name`, `output_path`, `epochs`, `tokenizer_epochs` 0, `warmup_epochs`, `batch_size`, LR fields,
  `train_val_split`, `seed`.
- `model_params.Split.finetune` (the head, validated at build): `features` = a list of `{"type": <entry>, ...}` from `model/Split/head/entries.py`'s
  `ENTRY_TYPES`; Split uses the z-filter head (`latent_power` + `latent_window`, `z_dim` 32, learned time pool rank 8, `spatial_k` 8, dropout 0.3,
  card 2026-12-10-z-filter-head). The tune entries (`tune_power`, `signed_window`, `signed_a`) and the raw baselines stay for the few-shot head.
- `training_params.finetune`: `pretrained_checkpoint`, `protocol` (a `configs/finetune_protocols.json` split + its `configs/Split/protocol_heads.json` head;
  mi_loso / p300_loso / mi_fewshot / p300_fewshot, tuned on DEV sets BNCI2015001 / BNCI2014009, never reported), `split` (`loso`, `subject_kfold`,
  `eval_subjects`, `kfold`, `blocked_kfold`, `fewshot`), LR fields, `epochs`, `class_weight`, `batch_size`, `seed`, `fit` (`sgd` | `closed_form`).

## Split (current state)

**Base since 2026-12-23 (user): v20b** `split_v20b_tiny_s1`, card docs/notes/cards/2026-12-23-split-v20-shrinkage.md. Raw EEG (trial z-score) plus the recording's
cross-spectrum S(f) go in; a learned removal step (`model/Split/band_map.py`) whitens each band before the encoder, and the decoder is D(s) z (`style.decoder` maps).
Training inputs are swapped to another person's recording style (`style.encoder` swap, `IO/style_swap.py`), the target stays the original; two donor views per window with a
correlation loss (`loss.corr_weight` 0.125). S(f) is per recording = one cap placement (`preprocess_params.recording_level`). Shrinkage is 0.001 in the removal
step (`style.removal_shrink`) and the swap (`preprocess_params.swap_shrink`), 0.05 in the decoder; without these keys both stay 0.05. Trained in two stages: v17
(`split_v17_tiny_s1`, `last.pth`), then 10 epochs of v20b; one stage from scratch is untested, so the templates still hold v10 and a new run is copied from
`configs/runs/split_v20b_tiny_s1/`. Against v18r (5%): person from z on BNCI2014001 0.616 -> 0.367, on BNCI2014009 0.709 -> 0.225, loso 55.1 -> 55.5 (tie; raw input,
not comparable with v10's 74.7). EEGMAT_workload: read the person across its two files
(`docs/files/2026-12-23-identity-levels/eegmat_cross.py`, 0.071, chance 0.028); the halves reading (0.84) names the file = the class. Line: v17 swap -> v18 consistency -> v18r per-recording S(f) -> v20b;
v19 (instance selective whitening) closed.

The earlier base **v10** (the paper's): `model/Split/plugin.py` (model_type Split): the encoder on a whitened, spectrally flattened input, a style encoder on the recording's per-channel
level / spectrum and channel correlation, a style mixer (spatial attention over z conditioned on s), FiLM of s on the mixed z, a linear patch decoder,
raw target. Base 2026-12-13 to 2026-12-23: **v10** `split_v10_tiny_s1` = v8 with `loss.unmasked_weight` 1.0, card docs/notes/cards/2026-12-12-split-v10-equal-weight.md:
z style leakage 0.264 -> 0.184, dataset share 0.217, recording 1-NN 0.313 (chance 0.239), swap ratio 1.402, loso 74.7 (v8 75.1). Line: v5 (linear
decoder, card 2026-12-11-simple-decoder) -> v6 (cepstral mean normalisation, loso +2.1, card 2026-12-12-split-v6-cmn) -> v8 (style input matched to
the CMN step, card 2026-12-12-split-v8-cmn-style) -> v10. Not adopted: v7 adversary, v9 no overlap (-2.5 loso), v12 / v13 30 s windows (v13 ties loso 74.1 and Sleep_EDFx 72.8 vs 73.0; user 2026-12-15: v10 stays; cards 2026-12-14-split-v12-30s, 2026-12-15-split-v13-30s-overlap, 2026-12-15-sleep-long-context), v11 raw style in the autoencoder
(dataset share 0.217 -> 0.348; the network is needed while training the encoder, card 2026-12-13-split-v11-raw-style).

The diffusion decoder is a separate paper and is not in the repo: code and cut text in `docs/paper/archive/2026-12-15_diffusion-cut/`, results in cards
2026-12-12-split-diffusion, 2026-12-13-split-augment, 2026-12-14-split-decoder-zcross and 2026-12-14-split-decoder-13M. User decisions: decoder work
has stopped; generation is a test of the split, not a data source, and is out of this paper (split pretraining, testing the context, testing the style network).

Postponed until the user asks: seeds 2 / 3 of v10, portability of the style network to another FM's encoder, the 60 s test.

## Architecture

```
datas/<split>/<Name>/loader.py  compile time only; MOABB datasets have none (metadata's moabb block -> IO/loader.py's MoabbLoader)
 └ cache_dataset.py    bandpass + notch + resample each CONTINUOUS recording, then cut epochs -> datas/<split>/<Name>/cache/*.npz
 └ IO/dataset.py       EEGDataset maps channels onto the 64 slots (valid_channels marks real ones), the input step (whitening + CMN, style
 │                     features); PretrainDataset (IO/wrappers.py) cuts windows -> patches and draws masks; MontageBatchSampler makes one-montage batches
 └ train_pretrain.py   masked pretraining through model/factory.py's plugin registry (Split only) and model/pretrain_loop.py
 └ train_finetune.py   frozen backbone -> feature cache (model/Split/finetune/feature_cache.py) -> FeatureHead (model/Split/head/), loso / few-shot
```

`model/Split/`: `backbone.py` (MaskedBackbone: embeddings, TSA encoder, the frozen SourceBank, position weights and the reconstruction loss;
MaskedTrainer; FinetuneModel), `encoder.py` (TSA blocks: temporal attention with FoPE, spatial attention with a relative coordinate bias, MoE FFN),
`embeddings.py`, `ffn.py`, `patches.py`, `source_bank.py` (the tune bank, frozen), `plugin.py` (SplitPretrain, StyleEncoder, RawStyle, StyleMixer,
SplitTrainer with the swap test), `head/` and `finetune/`. `model/EEGNet/EEGNet.py`: the EEGNet baseline (not a plugin).
`factory.py`: a pretrain checkpoint stores its `build_config`; `build_from_checkpoint` rebuilds a trained backbone from it, never from the editable run config.
`train_pretrain.py`: subject split by `IO/splits.py`'s `split_pretrain_subjects` -- person-disjoint per cohort; a subject's near-flat channels are padding.

## Who owns what

| Owner | Code | Configs |
|---|---|---|
| shared (every model) | `cache_dataset.py`, `datas/`, `IO/` (incl. `IO/splits.py`), `train_pretrain.py`, `model/base_*.py`, `model/factory.py`, `model/pretrain_loop.py`, `tools/misc/` | `compile.json`, `montages.json`, `finetune_protocols.json` |
| Split | `model/Split/`, `train_finetune.py` + `cache_feature.py`, `analyze.py` + `panels/` | `configs/Split/` |
| from-scratch baselines | `model/EEGNet/`, `train_baseline.py` | `configs/EEGNet/` |

## Outputs

A run writes to `output/<model_type>/<training_params.<mode>.output_path>` (`model_type` defaults to Split; `IO/config.py` SPLIT_OUTPUT).
Per backbone `output/Split/<backbone>/`: `pretrain/` (`checkpoint/last.pth` -- prefer it over `best.pth`; `artifacts/config.json`, `history.json`
(per-epoch curves incl. swap_ratio), `run_info.json`; `analysis/` the panels' numbers; `feature_cache/`), `finetune/<head>/<cell>/`
(`artifacts/group_eval.json`: per-subject `tail` = mean of the last 10 epochs' balanced accuracy, `last`, kappa; `finetune/run_<fold>/` head.pth,
history.json, predictions.npz).
`ls output/Split` shows the runs kept locally; older ones are in the Expansion archive. Figures live in the vault (`docs/figures/runs/...`), never in output/. Once a result is final, write it up in
`docs/notes/` as a report (template `docs/_templates/report.md`), copy the tables and scripts it cites to `docs/files/<report>/`.

## Data

`datas/<split>/<name>/metadata.json`: `data_metadata` (`acquisition.sample_frequency`, 1-indexed `channels`, `event_onset_seconds`, `moabb`
class/kwargs/window, optional `cohort`) and `data_structure` (per-subject files or `moabb_subject`). `datas/DATASETS.md` lists every dataset;
regenerate with `python -m tools.misc.dataset_inventory`. Read `docs/agents/finetune-evaluation.md` before reporting finetune numbers.
Never re-download a MOABB dataset: ask the user for the Expansion path.

## Agent docs

- Issues: GitHub Issues (IanHuangOwO/Qtome) via `gh`; labels `needs-triage` / `needs-info` / `ready-for-agent` / `ready-for-human` / `wontfix` --
  `docs/agents/issue-tracker.md`, `triage-labels.md`.
- Adding a dataset / model / montage / panel: `docs/agents/adding-a-*.md`. Raw downloads (NEMAR / MOABB, resumable, checksummed):
  `python -m tools.misc.fetch_datasets`.
- `.reshape(`/`.view(` silently scrambles data when it merges non-adjacent axes (it has hit training data three times): check any new one against
  `docs/agents/reshape-pitfalls.md`.
