# EEG Tokenizer

An EEG foundation model: **Choir** (Qlet 2026-10-27 to 2026-11-30, Qtome before, MeSAE before 2026-10-06) turns multi-channel EEG into per-patch sparse tune codes, pretrained by
masked reconstruction, then read by a small head on a frozen backbone. The retired MeFSQ model (discrete
FSQ codes; terms Expert, Code, Codebook, Expert View, pre-/post-VQ feature) is gone from the
code and its decision notes were removed; `docs/notes/decisions/0013-fuse-tokenizer-and-pretrain-into-one-run.md` records the switch.

## Data

**Trial**: a labelled segment as the source dataset defines it; event-anchored ones are cut
[event - 1 s, event + 4 s). Finetuning uses whole Trials.
_Avoid_: epoch, segment (for this meaning)

**Window**: the pretrain input unit, 5 s (1000 samples). Each Trial's real content is cut into its own
non-overlapping Windows, never spanning two Trials; a short leftover is dropped or zero-padded, and padding
is excluded from masking and the loss (`IO/preprocessing.py`'s `window_continuous_signal`).

**Patch**: one channel's 50-sample (0.25 s) slice of a Window, stepped by 25 (50% overlap): 39 per Window.
At 200 Hz a patch's FFT grid is 4 Hz (60 Hz lands on a bin, 50 Hz never does).

**Canonical montage / valid channels**: every dataset is mapped onto 64 channel slots named by one list
(`10-10`); under the native layout a dataset's non-10-10 channels fill slots its montage leaves free. Slots a
dataset does not fill are zero padding and `valid_channels` marks the real ones. Padded channels are
masked out of attention and the loss; a subject's near-flat channels (dead electrodes, the recording
reference) are treated as padding in pretraining. A **sub-montage** (`configs/montages.json`: motor-3,
p300-8, 10-20, bci-22, ...) is what channel subsampling cuts a dense cap down to.

**Channel layout**: which of a dataset's channels are kept -- **grid** (only the 64 canonical 10-10 names) or
**native** (every EEG channel; non-10-10 ones fill free slots; > 64 channels reduced to the 64 canonical sites, IDW
for missing ones). Native is the default for new runs (docs/notes/decisions/0023-real-channel-coordinates.md).
_Avoid_: real layout, real coordinates (old name for native; it never meant measured positions)

**Template / recorded positions**: where a channel sits -- MNE's standard position for its name (template, the
default) or the position that came with the dataset, aligned to MNE's head frame (recorded; `coords: recorded`).

**Cohort**: datasets recorded from the same people (`data_metadata.cohort`); the pretrain train/val
split keeps a person on one side for the whole cohort.

**Corpus size**: tiny / small / medium / large = 5 / 20 / 50 / 100% of every subject's Windows, nested.

## Model

**tune** (called *qlet* 2026-10-27 to 2026-11-30, *Q-atom* before and *stamp* before 2026-10-06; `atom` in code identifiers until 2026-12-01): one of K = 32 unit-norm waves of a patch position (a mix of 100 cosine basis functions, per-slot prior + a network of the pooled z), shared by all channels; each channel only scales it by its own amplitude `a`. Until 2026-11-04 a tune was a learned template `D` plus its Hilbert quadrature partner `H` (`a*D + b*H`, a static dictionary); that bank was removed.

**chorus**: the K tunes of one patch position together, sung by every channel at its own gains (Choir's picture: channels = singers).

**tune code**: the signed gain `a` per patch, channel and tune: `[N', C, S]` (the SourceBank has no phase term; the `[..., 2]` (a, b) layout with b = 0 was removed 2026-11-10). `a^2` is
power (induced activity, e.g. motor-imagery ERD); signed `a` keeps phase-locked content (evoked responses, P300).

**Every tune is active** at every patch position, shared by all channels, each channel
with its own gains -- so a tune's per-channel gains form a **mixing column** (an ICA-style topography).
Routed (top-k selected) tunes were removed (docs/notes/decisions/0022-routed-stamps-removed.md; `routed-stamps` branch).

**Sparsity budget**: the free scalars per channel (`2 * n_tunes` for the old quadrature tunes, `n_tunes` now) must stay well below
`patch_len`, or the active slots fit any patch and it stops being sparse coding (docs/notes/decisions/0011-matching-pursuit-residual-loss.md).

**Residual ordering** (`mp_loss`): matching-pursuit grading -- slots ranked by amplitude, each graded against
the residual the higher ranks leave (detached), so duplicate atoms earn nothing. Only while tunes train.

**Stage** (removed 2026-10-13): a group of encoder blocks at one temporal resolution, with the patch axis pooled by
2 between stages and upsampled back through gated skips. The encoder is now one stack at full patch resolution; the
pooled backbones (up to `choir_tiny_v4tr2`) can no longer be rebuilt.

**z**: the encoder output before the SourceBank, `[N', C, 100]`. The tune codes on visible input are close
to a fixed projection of each patch onto the templates, so a head on tune codes sees little of the
encoder's context; `latent_*` head entries read z instead.

**Spatial embedding**: the Fourier electrode-coordinate embedding plus the per-block directional relative
spatial bias, on or off together (`spatial_embedding`).

## Training

**Tokenizer phase**: epochs 1..`tokenizer_epochs`: every block runs with temporal attention only (no
spatial attention, no coordinate embedding), unmasked, so the SourceBank learns from single-channel content
(docs/notes/decisions/0013-fuse-tokenizer-and-pretrain-into-one-run.md).

**Masked phase**: the rest of the same run: spatial attention and the coordinate embedding on, masked
reconstruction with the mask curriculum counted from here. tunes stay trainable unless `freeze_tunes`.
The phase is a checkpoint buffer, restored on load.

**Mask mode / mixture**: one mask pattern per Window -- `channel_cluster` (a scalp region), `random_channel`,
`time_block` (runs of patches on every channel), `random_token` -- drawn from a mixture on a shared ratio
ramp, redrawn every masked epoch. `random` (one random_token mode) is the masking baseline. A lone masked
patch is visible through its neighbours (50% overlap), and the loss counts a sample as masked only if every patch
covering it is masked: token runs are 2 patches per channel (`time_run` 2, hiding 0.25 s fully), time-block holes
>= 3 patches on every channel.

**Channel subsampling**: removes (not masks) channels of a dense-cap Window down to a sub-montage, to train
sparse-cap robustness.

## Evaluation

**Cell**: one dataset under one protocol, e.g. `BNCI2014001_loso`. **Protocol**: split + head +
hyperparameters, frozen in `configs/finetune_protocols.json` (mi_loso, mi_fewshot, p300_loso, p300_fewshot).
**DEV set**: BNCI2015001 (MI) and BNCI2014009 (P300), used only to tune the protocols, never reported.
Reported: BNCI2014001, BNCI2014004 (3 channels), BNCI2014008 (P300).

**LOSO / fewshot**: leave-one-subject-out; within-subject calibration (per class, the first `train_fraction`
of trials in recording order train). **Purge**: dropping eval trials next to train trials (overlapping P300
windows).

**tail**: a run's score -- balanced accuracy averaged over the last 10 epochs, per subject, then over
subjects. Differences within +-3 points are ties at one pretrain seed.

## Current Choir defaults

What `configs/Choir/pretrain.template.json` builds (patch 100, stride 50, 8 blocks, 32 tunes; the same at every corpus size):

| module | what |
|---|---|
| `SpatialTemporalEmbeddings` | patch 100 -> 100, Fourier coordinate MLP (FoPE gives time position inside the attention) |
| `TSAEncoder` | 8 blocks at full patch resolution; block = temporal attention -> spatial attention (+ relative spatial bias) -> MoE FFN (4 routed + 1 shared, top-2), LayerScale, no norm in front of the sub-layers |
| `SourceBank` | 24 shared waves per patch, per-channel amplitudes |

Loss: nested reconstruction (strongest 3 / 6 / 12 / 32 tunes, weights 1/8, 1/8, 1/4, 1/2) + `ffn_lb` (0.01); visible samples weighted 0.1. One phase (`tokenizer_epochs` 0), 50 epochs. Masking: mixture (draw probability / max ratio: channel_cluster 0.35 / 0.3, random_channel 0.35 / 0.3, random_token runs 0.20 / 0.4, time_block 0.10 / 0.4)
+ channel subsampling. Channels: native layout, MNE template positions. Finetune head: tune_power + signed_a.

**Unit**: umbrella term in shared tooling (`model/base_*`, `tools/`) for whatever a model codes per patch --
a tune for Choir. Plugins: `model/<Name>/plugin.py`, docs/notes/decisions/0004-model-plugin-base-classes.md.
