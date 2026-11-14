---
type: guide
tags: [guide, evaluation, qlets]
---
# How the analysis figures get their numbers

One section per figure: what is measured, on which data, every step from the model to the plotted number, what the reference
(chance) is, and how the figure can mislead. Read it before drawing a conclusion from the figure; update it when the panel's
code changes. Numbers quoted are from `qlet_abl_band_s1`–`s3` (2026-11-14).

## atom_seed_match.png and atom_seed_match_gallery.png

Group panel `panels/group/atom_seed_match.py`, with `panels/shared/slot_match.py` (matching) and the pretrain panels
`slot_waves` (spectra, waves) and `slot_labels` (topographies). Question: do independently trained backbones (seeds) learn the
same slots? Needs at least two `--group` backbones. Rebuilt on 2026-11-14: before, the seeds were matched on the slots'
priors (`coef0`, the static part of the wave), which keep most of their random start; that gave matches near chance (0.27-0.29
against 0.22) and said nothing about the real slots.

### Step 1: each slot's real wave per recording (pretrain panel `slot_waves`, per seed)

- **Data:** four finetune datasets, TUAR, TUEV, CHB_MIT and PhysionetMI, 8 recordings each (spread out over the dataset's
  recordings), up to 40 random windows per recording (seeded per recording, so every backbone reads the same windows), 5 s each,
  z-scored per window, on the dataset's own channels (`slot_labels.finetune_batches`; the 64-slot layout comes from the
  backbone's BNCI2014009 impute64 loso cell). 32 recordings in all (TUEV gives 211 windows, the others 320).
- **Per patch:** the model runs unmasked (`encode_atoms`). In patch g, slot k has a wave = prior + the wave network's output
  for that patch, 100 samples (0.5 s at 200 Hz), scaled to unit length: w_g. Its weight is the slot's strength h_g in that
  patch (patches where the slot is weak count little).
- **Per recording and slot, two summaries:**
  - `shape`: the leading eigenvector of sum_g h_g w_g w_g^T (100 x 100): the one unit wave that best fits all the slot's
    waves of the recording, sign-free (a gain can flip a wave). Sign fixed so the largest entry is positive.
  - `spec`: sum_g h_g |FFT(w_g)|^2 / sum_g h_g: the weighted mean power spectrum, 51 bins, 0-100 Hz, 2 Hz apart.
- Saved: `output/Qlet/<backbone>/pretrain/analysis/slot_waves_<dataset>.npz` (shape [8, 32, 100], spec [8, 32, 51], strength).

### Step 2: matching the slots of two seeds (`slot_match`)

- **Spectral similarity (the matching measure):** per recording, amplitude spectrum a = sqrt(spec) scaled to unit length;
  similarity of slot i (seed A) and slot j (seed B) = a_A . a_B, a cosine over the 51 bins. Phase-free: only which frequencies
  the slot holds. Averaged over the 32 recordings -> a 32 x 32 matrix per pair of seeds.
- **Match:** one-to-one (Hungarian, `linear_sum_assignment`) maximising the summed spectral similarity.
- **Shape similarity (saved, not drawn):** |shape_A . shape_B| of the matched pairs, averaged over recordings. It depends on the
  timing inside the patch: two 10 Hz waves a quarter cycle apart score near 0.
- **Chance:** 100 draws; in each, seed B's slots are permuted independently in every recording, then averaged and matched
  the same way. This keeps how similar slots are inside a recording and breaks a slot identity that holds across recordings.
- **No cutoff:** a "same slot" threshold (0.9, set by hand on 2026-10-25 for the old prior-waveform similarity, never
  calibrated) was dropped on 2026-11-14; the figure shows the matched values against chance.

### Step 3: topography (pretrain panel `slot_labels`, held-out pretraining pool)

- **Data:** the first 300 held-out pretraining windows with at least 56 real channels; only the channels real in all of them
  (44 for these backbones). Not the same data as step 1.
- **Per patch:** the slot's per-channel gains a, sign-flipped so their channel mean is positive (`_signed_topo`).
- **Per slot:** leading eigenvector of sum_g h_g^2 a a^T over all patches: the scalp pattern that best fits the slot's gain
  pattern, sign-free (`slot_labels.npz`, `topo`).
- **Comparison** (`atom_seed_match.aligned_topographies`): the channels all backbones share, common-average reference, unit
  length; similarity = |w_A . w_B|.

### What each panel shows

- **(a1-a3)** the spectral similarity matrix of each pair of seeds, rows and columns in matched order (diagonal = matched pairs).
- **(b)** the matched spectral similarity of every slot, sorted, one line per pair; grey = 99th percentile of the chance matches.
- **(c)** peak frequency (argmax of the slot's mean spectrum over all recordings, 2 Hz bins) of each slot against its match.
- **(d)** spectral against topography similarity of every matched pair; grey = mean topography similarity of the unmatched
  pairs, dotted = their 95th percentile. Title: how often the matched slot is also the closest topography (chance 1/32).
- **(e)** maps of the 8 most reproducible slots of the first seed (reproducible = highest worst match over the other seeds), with
  their matches in the other seeds and the |cos| of each.
- **Gallery:** every slot of the first seed, most reproducible first: mean spectrum (dB, normalised to its peak) of the slot and
  its matches, and their dominant waves on the first recording (sign-aligned to the first seed).

### Result (2026-11-14, three seeds)

| pair | matched spectral similarity, mean (min) | chance mean / 99th percentile | topography of matched pairs | matched = closest topography |
|---|---|---|---|---|
| s1 vs s2 | 0.93 (0.74) | 0.51 / 0.68 | 0.87 | 13/32 |
| s1 vs s3 | 0.93 (0.81) | 0.51 / 0.69 | 0.93 | 14/32 |
| s2 vs s3 | 0.92 (0.76) | 0.51 / 0.68 | 0.87 | 14/32 |

Unmatched pairs: topography |cos| mean 0.60, 95th percentile 0.98. Shape |cos| of the matched pairs: 0.44-0.55.

### How it can mislead

- **High floor of the spectral cosine.** Spectra are never negative, so two unrelated slots still share power wherever both have
  some: two flat spectra give 1, two broad slow (1/f-like) spectra give a high value. Hence chance near 0.5, not 0. A match is
  strong evidence for narrow-band slots (alpha, a beta peak) and weak for broadband, slow and line-noise slots.
- **The chance level tests identity across recordings, not "a different backbone".** Any set of 32 slots that tiles 0-100 Hz the
  same way would also match well. Not yet run: the same match against a backbone that should differ (untrained, or another
  recipe); if that also gives about 0.9, the figure shows frequency coverage, not learned slots.
- **Hungarian forces a partner.** Every slot gets one, even when no real counterpart exists; read the lowest values of (b), not
  only the mean.
- **Topography separates slots poorly here.** Most slots share one front-to-back gradient (posterior positive, frontal negative),
  so unmatched pairs reach 0.98 at the 95th percentile and "matched = closest topography" is only 13-14 of 32. High topography
  similarity of a matched pair is weak evidence on its own.
- **Spectrum and topography come from different data** (32 finetune recordings against 300 held-out pretraining windows).
- **Shape is not part of the match.** Matched beta and slow slots hold the same band at different timing inside the patch
  (shape |cos| 0.44-0.55); only the alpha slots also match in shape.
- **Peak frequency** is on a 2 Hz grid (100-sample patches); slots near 0 Hz are drift, not a rhythm.
- **Three seeds of one recipe.** Other figures' Hz labels (slot_labels, atom_maps, the task filter's 45 Hz rule) use the peak of the
  slot's source spectrum (`slot_peaks`, slot_labels numbers, 1 Hz bins, held-out pretraining pool) since 2026-11-14; it agrees with
  panel (c)'s peak except for the line-noise slots (source 15-19 Hz, wave 60 Hz).
