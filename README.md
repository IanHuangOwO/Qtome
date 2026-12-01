# EEG Tokenizer

An EEG foundation model that turns multi-channel EEG into interpretable per-patch features.
The model is **Choir** (called Qtome before 2026-10-27): a temporal-spatial attention (TSA) encoder feeds a **tune dictionary**
(TuneBank), and each patch is reconstructed as a linear sum of learned waveform templates. It is
pretrained with masked reconstruction on a multi-dataset corpus, then frozen. Downstream tasks read
either the encoder output directly (a linear probe) or the tune codes (a structured head).

> An earlier discrete tokenizer, MeFSQ (FSQ/VQ), has been removed.

## How it works

```
raw dataset files
  → datas/<split>/<Name>/loader.py     read recordings; cut event trials (event −1 s … +4 s) or fixed windows
  → cache_dataset.py                   bandpass 0.5–100 Hz + resample to 200 Hz per continuous recording,
                                       then cut; drop flat-line windows; bake per-subject .npz caches
  → IO/dataset.py                      map onto 64 channel slots (native layout: every EEG channel of the
                                       dataset, at MNE template positions; missing → padding), z-score,
                                       Trial → Windows → Patches; one-montage batches
  → train_pretrain.py                  tokenizer phase (unmasked) → masked phase, one run
  → cache_feature.py / train_finetune.py   frozen backbone → cached features → small head
```

- **Patches.** 5 s windows (1000 samples at 200 Hz) are cut into 39 patches of 50 samples with a
  stride of 25 (50 % overlap). The model input is `[B, C=64, N=39, L=50]`.
- **Encoder.** 8 TSA blocks (temporal attention → spatial attention → MoE FFN, with LayerScale) at
  full patch resolution (no pooling of the patch axis). Electrode positions enter through a Fourier coordinate
  embedding and a relative spatial bias in every block; an optional relative temporal bias does the
  same for time lags.
- **tunes.** A tune is a unit-norm temporal template `D` plus its quadrature partner `H`. Each
  tune adds `a·D + b·H` to a channel, which gives an amplitude and a phase per channel; the
  per-channel gains of one tune form a topography. The dictionary is static: 16 tunes, all active
  on every patch (routed top-k tunes were removed, `docs/notes/decisions/0022-routed-stamps-removed.md`). Downstream heads read the
  encoder output z; the tunes are the reconstruction objective and an interpretable view.
- **Sparsity budget (a hard limit).** Keep `2·n_tunes < patch_len` with
  margin. Past that line the active tunes can fit any patch exactly and the model stops doing
  sparse coding (`docs/notes/decisions/0011-matching-pursuit-residual-loss.md`). The current budget is 2·16 = 32 against a `patch_len` of 50.
- **Two-phase pretraining** (`docs/notes/decisions/0013-fuse-tokenizer-and-pretrain-into-one-run.md`). In the *tokenizer phase* every block runs with
  temporal attention only and no masking. In the *masked phase* spatial attention and the
  coordinate embedding switch on and the masking curriculum starts (channel clusters, random
  channels, token runs, time blocks, plus channel subsampling to sparse montages).
- **Loss.** Patch MSE (visible patches count at 0.1 of masked ones) + a per-atom matching-pursuit
  term (`mp`: tunes ranked per patch by strength, each trained on what the stronger ones left, so a
  duplicate earns nothing) + MoE load balance. Tested and removed: an overlap-added trial MSE
  (`docs/notes/decisions/0021-trial-term-removed.md`: without it neighbouring patches agree better), a masked STFT loss (`0019`: it
  restores masked band power but did not reach the tasks), and a merged nested loss (`0018`).
- **Evaluation.** Each backbone change is judged by its own mechanism metric on held-out windows
  (`docs/notes/decisions/0020-mechanism-first-evaluation.md`: coordinate / time / skip ablations, seam disagreement, tune usage, masked band
  power, a closed-form ridge probe), not by single-seed finetuning, which runs only when a recipe is
  frozen.

The default model has about 2.26M parameters; the TuneBank is under 1 % of them. `CONTEXT.md`
has the canonical terms and `docs/notes/` (decisions numbered `NNNN-`, cards, reports) the reasoning behind each choice.

## Setup

```bash
pip install -r requirements.txt   # plus a CUDA build of PyTorch
```

Use an environment that has `mne` (and `moabb`) installed. Without `mne`, `IO/channels.py` silently
falls back to flat polar channel coordinates from `metadata.json` instead of MNE 3-D positions,
and finetune numbers are then not comparable.

## Usage

```bash
# 1. Compile raw datasets into per-subject caches (verification runs automatically)
python cache_dataset.py --config configs/compile.json            # --dataset NAME, --verify-only

# 2. Pretrain a backbone
mkdir -p configs/runs/<backbone>
cp configs/Choir/pretrain.template.json configs/runs/<backbone>/pretrain.json   # set model_name, output_path,
#                                                            window_fraction (tiny 0.05 / small 0.2)
python train_pretrain.py --config configs/runs/<backbone>/pretrain.json

# 3. Finetune a head on the frozen backbone (the feature cache is built on first use)
cp configs/Choir/finetune.template.json configs/runs/<backbone>/finetune/<head>/<dataset>_<split>.json
#    set pretrained_checkpoint, output_path, protocol / split in the copy
python train_finetune.py --config configs/runs/<backbone>/finetune/<head>/<dataset>_<split>.json

# Any config value can be overridden on the command line (dotted path, JSON value)
python train_finetune.py --config <cfg> --set model_params.Choir.finetune.spatial_k=8

# Experiments: a sweep file -> queue plan; run_queue runs it resumably, a few jobs at a time
python -m tools.misc.sweep configs/Choir/sweeps/<sweep>.json > output/queue/<plan>.plan
python -m tools.misc.run_queue output/queue/<plan>.plan --max-parallel 2 --threads 8

# Analysis
python analyze.py list                                            # every panel
python analyze.py pretrain --run <backbone> [--preset quick] [--panel <name> ...] [--redraw]
python analyze.py pretrain --panel profile [--train]              # parameter counts + timing
python analyze.py group --group base=<backbone> --group X=<backbone> --ref base
python -m panels.group.summary 'output/Choir/<backbone>/finetune/<head>/*'
```

The files in `configs/*.template.json` are starting points and are never run directly. Real run
configs go in `configs/runs/`, which is git-ignored because every run saves its effective config
in `output/.../artifacts/config.json`. See `configs/README.md`.

**Finetune.** A head is a list of feature entries (`model_params.Choir.finetune.features`), each
with its own spatial filter: tune-code entries (`tune_power`, `signed_a`, ...), latent entries
on the encoder output z (`latent_signed` is the linear probe), and raw-signal baselines. The default head
reads only the tunes: `tune_power` (MI) and `signed_a` (signed gains, P300); swapping `signed_a` for
`latent_signed` gives a stronger head on MI few-shot. Splits
(`training_params.finetune.split.type`): `loso`, `subject_kfold`, `eval_subjects`, `kfold`,
`blocked_kfold`, `fewshot`. Frozen protocols (`configs/finetune_protocols.json`: `mi_loso`,
`mi_fewshot`, `p300_loso`, `p300_fewshot`) were tuned on development sets only. Read
`docs/agents/finetune-evaluation.md` before you report or compare finetune numbers.

## Outputs

```
output/Choir/<backbone>/          # every Choir run; archive/ beside the backbones
  pretrain/
    checkpoint/{best,last}.pth    # prefer last.pth: best.pth locks onto easy curriculum epochs
    artifacts/config.json
    visualization/                # training dashboard, reconstruction snapshots
    analysis/                     # analyze.py pretrain panels (numbers)
    feature_cache/                # regenerable features for finetuning
  finetune/<head>/<dataset>_<split>/
    artifacts/group_eval.json     # per-subject balanced accuracy (tail = mean of the last 10 epochs)
output/EEGNet/finetune/compass/<dataset>_<mode>_seed<k>/   # from-scratch baseline (train_baseline.py)
output/Choir/<name>_analysis/       # numbers of the multi-backbone analysis (name = what the backbones' names share); figures: docs/figures/ (curated write-ups: docs/notes/)
output/Choir/archive/<date>_<topic>/     # superseded experiments, grouped by topic
```

## Repository layout

| Path | What |
|---|---|
| `train_pretrain.py`, `train_finetune.py` | Training entry points |
| `cache_dataset.py`, `cache_feature.py` | Dataset compilation and frozen-backbone feature caching |
| `analyze.py`, `panels/` | Analysis entry point and its panels: one file per analysis (`panels/pretrain/`, `panels/group/`, `shared/`, `kit/`) |
| `model/Choir/` | `embeddings.py`, `ffn.py`, `encoder.py` (`TSABlock`, `TSAEncoder`), `tune_bank.py`, `patches.py`, `head/` (finetune `FeatureHead`, entries, config, `TuneExtractor`), `Choir.py` (`ChoirPretrain`, losses, `FinetuneModel`), `plugin.py` (registry glue, trainer) |
| `model/` | Plugin base classes and `factory.py` (`MODEL_REGISTRY`, `build_from_checkpoint`) |
| `IO/` | Loading, preprocessing (windowing, patching, normalization), masking |
| `datas/pretrain/`, `datas/finetune/` | One folder per dataset: `loader.py`, `metadata.json`, git-ignored `raw/` and `cache/` |
| `tools/` | `analysis/` (calculation), `viz/` (rendering), `panels/` (analysis units), `misc/` (sweeps, queue, corpus and inventory scripts) |
| `configs/` | Templates, `compile.json`, `montages.json`, `finetune_protocols.json`, `sweeps/` |
| `docs/` | Agent how-tos, finetune caveats (ADRs, cards and reports are kept locally, not in git) |

## Datasets

`datas/DATASETS.md` lists every dataset with its paradigm, benchmark membership (EEG-FM-Bench /
EEG-FM-Compass), subject count, event position, compiled hours and status, plus candidates on hold and
archived ones. The file is generated, so regenerate it with `python -m tools.misc.dataset_inventory` after you add or compile a dataset.
Pretraining splits train/val by person, per cohort, so no subject's data appears in both.

## Further reading

- `CONTEXT.md`: canonical terms
- `docs/notes/00NN-*`: architecture decisions (tune dictionary 0009, matching-pursuit loss 0011,
  two-phase run 0013, loss trimming 0015, finetune heads 0016, nested loss 0018)
- `docs/agents/`: how-tos for adding a model, dataset, montage or tool, plus reshape pitfalls
- `CLAUDE.md`: detailed developer and agent reference
