"""The training-time views of an EEGDataset: PretrainDataset (windows -> patches with masks), FinetuneDataset (trials), and the montage-batching sampler."""
import torch
from torch.utils.data import Dataset, Sampler
from typing import List, Dict, Optional, Any

from IO.channels import load_montage_channels
from IO.masking import MaskingStrategy, build_masking_strategy_from_config
from IO.preprocessing import num_patches, slice_patches, window_continuous_signal


def _resolve_default_patch_len(base_dataset: 'EEGDataset') -> int:
    model_type = base_dataset.config.get('training_params', {}).get('pretrain', {}).get('model_type', 'Split')
    preprocess = base_dataset.config.get('model_params', {}).get(model_type, {}).get('preprocess', {})
    return preprocess.get('patch_length', 200)


class PretrainDataset(Dataset):
    """
    Wraps EEGDataset for masked pretraining.
    Yields: (x_patches, coords, mask, time_indices, label, valid_channels)
      x_patches:      [C, P, L]
      coords:         [C, 3]
      mask:           [C * P] bool
      time_indices:   [P]
      label:          scalar
      valid_channels: [C] bool, True = real (not zero-padded) channel
    """
    def __init__(
        self,
        base_dataset: 'EEGDataset',
        patch_len: Optional[int] = None,
        patch_stride: Optional[int] = None,
        masking_strategy: Optional[MaskingStrategy] = None,
    ):
        self.base_dataset = base_dataset
        if patch_len is None:
            patch_len = _resolve_default_patch_len(base_dataset)
        self.patch_len = patch_len
        self.patch_stride = patch_stride or patch_len
        self.num_patches = num_patches(base_dataset.data.shape[-1], self.patch_len, self.patch_stride)

        # Per-trial (channel, patch) validity -- excludes zero-padded channels AND, for an
        # assembled window's zero tail (window_continuous_signal), patches that start past
        # the window's real content. Fixed after construction; every mask is drawn inside it.
        self._valid_masks = self._build_valid_masks()
        self.set_masking(masking_strategy or build_masking_strategy_from_config({}))

        n = len(base_dataset)
        print(f"\n--- PretrainDataset ---")
        print(f"  {n} trials | {self.num_patches} patches/trial (patch_len={self.patch_len}, "
              f"patch_stride={self.patch_stride}) | {self.masking_strategy.describe()}")
        print(f"----------------------------\n")

    def _build_valid_masks(self):
        """Per-trial [Nc*num_patches] bool -- True at (channel, patch) positions that are
        BOTH a real (not zero-padded) channel and a genuinely-real patch position (a
        patch whose start sample falls within [row_valid_start, row_valid_end) -- outside
        that, whether an assembled window's tail pad or an event-anchored trial's own
        leading/trailing pad near a recording edge, it's padding, see
        IO/preprocessing.py's window_continuous_signal / cut_event_window). Masks are never
        drawn outside it, so masking never spends its budget on content that's already
        known-zero."""
        bd = self.base_dataset
        patch_starts = torch.arange(self.num_patches) * self.patch_stride  # [P]
        masks = []
        for trial_idx in range(len(bd)):
            coords_idx = bd.trial_to_coords_idx[trial_idx]
            valid_channels = bd.all_valid_channels[coords_idx]           # [Nc] bool
            valid_patch = (patch_starts >= bd.row_valid_start[trial_idx]) \
                & (patch_starts < bd.row_valid_end[trial_idx])           # [P] bool
            masks.append((valid_channels.unsqueeze(1) & valid_patch.unsqueeze(0)).reshape(-1))
        return masks

    def set_masking(self, masking_strategy: MaskingStrategy):
        """(Re)draw every trial's mask ([C*N] bool) from the strategy's current epoch (the
        training loop calls this every masked epoch, see train_pretrain.py). Any DataLoader
        built on this dataset must be rebuilt afterwards (with persistent_workers, workers hold
        their own copy of the dataset from spawn time)."""
        self.masking_strategy = masking_strategy
        bd = self.base_dataset
        norm = bd._normalize_label
        name_to_idx = {norm(n): i for i, n in enumerate(bd.channel_names)}
        to_idx = lambda montages: [[name_to_idx[norm(n)] for n in load_montage_channels(m) if norm(n) in name_to_idx]
                                   for m in montages]
        for mode in masking_strategy.modes:                                 # MontageMask: the same channel lookup
            if hasattr(mode, 'montage_idx') and mode.montage_idx is None:
                mode.montage_idx = to_idx(mode.montages)
            if hasattr(mode, 'cap_idx') and mode.cap_idx is None:           # the distinct real caps of the corpus (valid channel sets)
                mode.cap_idx = sorted({tuple(v.nonzero().flatten().tolist()) for v in bd.all_valid_channels if int(v.sum()) >= mode.min_keep})
                mode.cap_idx = [list(c) for c in mode.cap_idx]
        if getattr(self, 'lazy_masks', False):                              # v26: a window's mask is drawn when it is read (the pool is several times what an epoch uses)
            self._masks = None; return
        self._masks = [masking_strategy.generate(bd.Nc, self.num_patches, self._valid_masks[i], bd.all_coords[bd.trial_to_coords_idx[i]])
                       for i in range(len(bd))]

    def __len__(self):
        return len(self.base_dataset)

    pair_on = False       # train_pretrain.py turns the style_pair draw on for its train / val sets; panels and eval scripts read raw windows
    two_views = False     # train_pretrain.py: loss.corr_weight set (v18): training windows also come in a second donor's style
    fixed_draws = False   # validation (train_pretrain.py): the pair's perturbation drawn from the window index, the same in every epoch and run

    def _xspec_full(self, trial_idx, xs, keep):
        """Option 1 (card 2026-12-16-split-style-perturbation): the style inputs from the full cross-spectrum xs = (S [96, k, k], live slots [k]),
        and with preprocess_params.style_pair the perturbed view (IO/dataset.py style_pair): mode 'pair' (option 1) x2 [C, N, L] patches and its
        style inputs xs2_*; mode 'input' (D3, card 2026-12-16-split-content-style-rethink) x_in, the swapped window that replaces the model
        input, while the target and the style inputs stay the original's; mode 'pair_same' (D2) x2 only, the swapped window as a second view
        decoded with the original's style to the original. lambda_m null: no re-colour."""
        import numpy as np
        import zlib
        from IO.dataset import style_pair, xspec_inputs, xspec_style
        bd = self.base_dataset; S, pos = xs; Nc = bd.Nc
        ins = lambda S_: xspec_inputs(*(torch.as_tensor(t) for t in xspec_style(S_, np.ones(len(pos), bool), pos, Nc)), keep)
        lp, coh = ins(S)
        out = {'xs_logp': lp, 'xs_coh': coh, 'xs_keep': keep}
        full_S = bool(bd.assembly_params.get('align_S'))   # option 1b: the cross-spectrum itself on the slots, for the alignment module

        def on_slots(S_):
            T_ = torch.zeros(S_.shape[0], Nc, Nc); T_[:, torch.as_tensor(pos)[:, None], torch.as_tensor(pos)] = torch.as_tensor(S_).float()   # float32 (with fp16 S, eigh failed in the first smoke run; cause not isolated)
            return T_
        if full_S:
            out['xs_S'] = on_slots(S)
        cfg = bd.assembly_params.get('style_pair')
        if not cfg or not self.pair_on or len(pos) < 2:
            return out
        seed = zlib.crc32(f'pair:{trial_idx}'.encode()) if self.fixed_draws else int(torch.randint(2 ** 31, (1,)))
        rng = np.random.default_rng(seed)
        rec = bd.trial_to_coords_idx[trial_idx]
        donors = getattr(self, '_donors', None)
        if donors is None:                         # recordings with a full S and >= 2 live channels
            donors = self._donors = [j for j, t in enumerate(bd.all_xspec) if t is not None and len(t[1]) >= 2]
        d = donors[rng.integers(len(donors))]
        while d == rec:
            d = donors[rng.integers(len(donors))]
        co = np.asarray(bd.all_coords[rec], np.float64)[pos]; Sd, pd = bd.all_xspec[d]
        a, e = int(bd.row_valid_start[trial_idx]), int(bd.row_valid_end[trial_idx])
        x = torch.as_tensor(bd.data[trial_idx]).double().numpy()
        x2s, S2 = style_pair(x[pos][:, a:e], S.astype(np.float64), co, Sd.astype(np.float64), np.asarray(bd.all_coords[d], np.float64)[pd], rng,
                             None if cfg.get('lambda_m', (0.05, 0.30)) is None else tuple(cfg.get('lambda_m', (0.05, 0.30))), cfg.get('equaliser', 'replace'))
        x2 = np.zeros_like(x); x2[pos, a:e] = x2s
        if cfg.get('mode', 'pair') in ('input', 'pair_same'):   # D3: the swapped window replaces the input; D2: it is the second view, no S'
            out['x_in' if cfg['mode'] == 'input' else 'x2'] = slice_patches(torch.from_numpy(x2).float(), self.patch_len, self.patch_stride)[0]
            return out
        lp2, coh2 = ins(S2)
        out.update(x2=slice_patches(torch.from_numpy(x2).float(), self.patch_len, self.patch_stride)[0], xs2_logp=lp2, xs2_coh=coh2)
        if full_S:
            out['xs2_S'] = on_slots(S2)
        return out

    OWN_STYLE, SAME_DATASET = 0.25, 0.5   # v17: share of windows left in their own style; share of donors from the same dataset

    def _donor(self, rec, rng):
        """A donor recording, never the same person's: half the time of the same dataset, else of another cohort with at least half as many live electrodes."""
        bd = self.base_dataset
        if getattr(self, '_live_n', None) is None:
            import numpy as np
            self._live_n = np.array([len(t[1]) if t is not None else 0 for t in bd.all_xspec])
            self._ds, self._co, self._su = np.array(bd.all_task_dataset), np.array(bd.all_cohort), np.array(bd.all_task_subject)
        ok = (self._live_n >= 2) & (self._live_n >= 0.5 * self._live_n[rec]); ok[rec] = False
        same, other = ok & (self._ds == self._ds[rec]) & (self._su != self._su[rec]), ok & (self._co != self._co[rec])
        pick = same if (rng.random() < self.SAME_DATASET and same.any()) or not other.any() else other
        return int(rng.choice(pick.nonzero()[0])) if pick.any() else None

    def _style_swap(self, trial_idx, hid, second=False):
        """v17 (card 2026-12-22-split-v17-style-swap-training): the input window in a donor's style and the statistics the model reads. Hidden samples
        are set to 0 before the electrodes are mixed and the map is made from the visible electrodes only, so nothing hidden reaches the input.
        second: another donor for the same window and mask (validation's donor-shift metric; v18's second training view), never the own style.
        -> x_in [Nc, N, L], xs_in_S the input's cross-spectrum (visible electrodes), xs_S the original recording's (every live electrode)."""
        import zlib
        import numpy as np
        from IO.style_swap import apply_maps, donor_on, swap_maps
        bd = self.base_dataset; rec = bd.trial_to_coords_idx[trial_idx]; S, pos, *D = bd.all_xspec[rec]; S = S.astype(np.complex128)
        group = getattr(self, '_group', None)
        rng = np.random.default_rng(zlib.crc32(f"swap{'2' if second else ''}:{trial_idx if group is None else f'group{group}'}".encode()) if self.fixed_draws or group is not None else int(torch.randint(2 ** 31, (1,))))
        a, e = int(bd.row_valid_start[trial_idx]), int(bd.row_valid_end[trial_idx]); x = bd.data[trial_idx].double().numpy()
        seen = np.zeros(x.shape, bool)                                         # a sample is visible if any patch over it is
        for n in range(hid.shape[1]):
            seen[:, n * self.patch_stride:n * self.patch_stride + self.patch_len] |= ~hid[:, n].numpy()[:, None]
        x = np.where(seen, x, 0.0); see = np.flatnonzero(seen[pos][:, a:e].any(1)); p = pos[see]; S1 = S[:, see][:, :, see]; D1 = [q[:, see][:, :, see] for q in D]
        d = self._donor(rec, rng) if self.pair_on and (rng.random() >= self.OWN_STYLE or second) and len(see) >= 2 else None
        if d is not None:
            co = np.asarray(bd.all_coords[rec], np.float64)[p]; Sd, pd, *Dd = bd.all_xspec[d]; on = lambda q: donor_on(q.astype(np.complex128), np.asarray(bd.all_coords[d], np.float64)[pd], co)
            M = swap_maps(S1, on(Sd), bd.assembly_params.get('swap_shrink', 0.05), bd.assembly_params.get('swap_bins', 'band'), (D1[0], on(Dd[0])) if bd.assembly_params.get('swap_rotation') else None)   # swap_rotation (v21g): the donor's rotation too
            y = np.zeros_like(x); y[p, a:e] = apply_maps(x[p, a:e], M, bd.assembly_params['sample_freq']); x = np.where(seen, y, 0.0)
            S1 = M @ S1 @ M.conj().transpose(0, 2, 1); D1 = [M[:45] @ q @ M[:45].conj().transpose(0, 2, 1) for q in D1]

        def on_slots(S_, q):
            T_ = np.zeros((S_.shape[0], bd.Nc, bd.Nc), np.complex64); T_[:, q[:, None], q] = S_; return torch.from_numpy(T_)
        return {'x_in': slice_patches(torch.from_numpy(x).float(), self.patch_len, self.patch_stride)[0], 'xs_in_S': on_slots(S1, p), 'xs_S': on_slots(S, pos),
                **({'xs_in_D': on_slots(D1[0], p), 'xs_D': on_slots(D[0], pos)} if D else {})}   # v21b (card 2026-12-24-split-v21-1hz-rotation): the burst covariances

    def __getitem__(self, trial_idx):
        self._group = None                         # v26 (RecordingBatchSampler): (window, seed); the windows of one recording in a batch share the seed, so they get the same donors
        if isinstance(trial_idx, tuple):
            trial_idx, self._group = trial_idx
        if self._masks is not None: mask = self._masks[trial_idx]
        else:                                      # v26: the windows of a group share one mask, so the hidden AdaSN measures the same electrodes in all of them
            with torch.random.fork_rng(devices=[]):
                if self._group is not None: torch.manual_seed(self._group)
                mask = self.masking_strategy.generate(self.base_dataset.Nc, self.num_patches, self._valid_masks[trial_idx], self.base_dataset.all_coords[self.base_dataset.trial_to_coords_idx[trial_idx]])
        if self.base_dataset.assembly_params.get('unmasked_input'):   # card 2026-12-22-split-v10-distill: no mask, so the visible-set input is the whole-set one finetune reads
            mask = torch.zeros_like(mask)

        x, y = self.base_dataset[trial_idx]
        x_patches, time_indices = slice_patches(x, self.patch_len, self.patch_stride)

        coords_idx = self.base_dataset.trial_to_coords_idx[trial_idx]
        coords     = self.base_dataset.all_coords[coords_idx]
        valid_channels = self.base_dataset.all_valid_channels[coords_idx]
        vis = self.base_dataset.all_vis[coords_idx] if getattr(self.base_dataset, 'all_vis', None) else None
        if vis is not None:                        # trial_visspec2raw (card 2026-12-10-remix-decoder): whiten each patch's visible channels after the mask is drawn
            hid = mask.view(x_patches.shape[0], -1)
            from IO.dataset import visible_input   # local: IO.dataset imports this module
            bd = self.base_dataset
            x_patches = visible_input(bd.data[trial_idx], hid, vis, self.patch_len, self.patch_stride, (bd.row_valid_start[trial_idx], bd.row_valid_end[trial_idx]))
        if getattr(self.base_dataset, 'target', None) is not None:   # trial_ea2raw / trial_raw2rc: a separate reconstruction target (pretrain_loop.recon_target)
            t_patches = slice_patches(self.base_dataset.target[trial_idx], self.patch_len, self.patch_stride)[0]
            y = {'target': t_patches}
            style = self.base_dataset.all_style[coords_idx] if getattr(self.base_dataset, 'all_style', None) else None
            if style is not None:                  # trial_easpec2raw: the recording's style (card 2026-12-10-style-encoder-v2)
                if vis is not None and self.base_dataset.assembly_params.get('style_visible'):   # v14: style from the channels the mask leaves visible
                    from IO.dataset import visible_style
                    hid = mask.view(x_patches.shape[0], -1)
                    keep = (self._valid_masks[trial_idx].view_as(hid) & ~hid).any(1)
                    style = visible_style(style, vis, keep)
                y['style'], y['style_corr'] = style

        xs = self.base_dataset.all_xspec[coords_idx] if getattr(self.base_dataset, 'all_xspec', None) else None
        if xs is not None:                         # v15 (card 2026-12-15-split-v15-predicted-norm): the recording's cross-spectrum, the window's kept channels
            from IO.dataset import xspec_inputs
            hid = mask.view(x_patches.shape[0], -1)
            keep = valid_channels & (self._valid_masks[trial_idx].view_as(hid) & ~hid).any(1)
            y = {'target': x_patches if not isinstance(y, dict) else y['target']}
            if xs[0].dtype.kind == 'c':            # v17: the complex cross-spectrum and the full swap
                from IO.dataset import xspec_style
                import numpy as np
                y.update(self._style_swap(trial_idx, hid)); x_patches = y.pop('x_in')
                if (self.fixed_draws or self.two_views) and self.pair_on:
                    v2 = self._style_swap(trial_idx, hid, second=True); y.update(x_in2=v2['x_in'], xs_in2_S=v2['xs_in_S'], **({'xs_in2_D': v2['xs_in_D']} if 'xs_in_D' in v2 else {}))
                lp, coh = xspec_inputs(*(torch.as_tensor(t) for t in xspec_style(xs[0].real.astype(np.float64), np.ones(len(xs[1]), bool), xs[1], self.base_dataset.Nc)), valid_channels)
                y.update(xs_logp=lp, xs_coh=coh, xs_keep=valid_channels, xs_rec=int(coords_idx))   # the style network reads the whole recording: s reaches the decoder only
            elif xs[0].ndim == 3:                  # option 1 (card 2026-12-16-split-style-perturbation): the full S on the live channels
                y.update(self._xspec_full(trial_idx, xs, keep))
                if 'x_in' in y:                    # D3: the model reads the swapped window, the target stays the original
                    x_patches = y.pop('x_in')
            else:
                lp, coh = xspec_inputs(torch.as_tensor(xs[0]), torch.as_tensor(xs[1]), keep)
                y.update(xs_logp=lp, xs_coh=coh, xs_keep=keep)
        refs = self.base_dataset.all_refs[coords_idx] if getattr(self.base_dataset, 'all_refs', None) else None
        if refs is not None:                       # S-raw (card 2026-12-15-split-raw-soft-in): the style encoder's reference windows of the recording
            r, n_r = refs
            hid = mask.view(x_patches.shape[0], -1)
            keep = (self._valid_masks[trial_idx].view_as(hid) & ~hid).any(1)   # a channel hidden at every patch of this window: left out of the style input
            y = {**(y if isinstance(y, dict) else {'target': x_patches}),   # keeps the xs_* inputs when both are on
                 'refs': slice_patches(r[:, :, :x.shape[-1]].float(), self.patch_len, self.patch_stride)[0],   # [n_ref, Nc, N, L]
                 'ref_valid': torch.arange(r.shape[0]) < n_r, 'ref_keep': keep}
        return x_patches, coords, mask, time_indices, y, valid_channels


class MontageBatchSampler(Sampler):
    """Batches of one montage (real-channel set) each, so a batch can drop the canonical
    channels none of its windows has (model/pretrain_loop.py's unpack_batch): most datasets fill
    only part of the 64-channel montage (Dreyer2023 27), and padded channels cost as much
    compute as real ones. Windows are shuffled within each montage, cut into batches, and
    the batch order is shuffled (shuffle=False: montages in order, windows in order)."""
    def __init__(self, dataset: PretrainDataset, batch_size: int, shuffle: bool):
        bd = dataset.base_dataset
        groups: Dict[tuple, List[int]] = {}
        for i in range(len(bd)):
            key = tuple(bd.all_valid_channels[bd.trial_to_coords_idx[i]].nonzero().flatten().tolist())
            groups.setdefault(key, []).append(i)
        self.groups, self.batch_size, self.shuffle = list(groups.values()), batch_size, shuffle

    def _batches(self):
        out = []
        for g in self.groups:
            g = [g[j] for j in torch.randperm(len(g)).tolist()] if self.shuffle else g
            out += [g[k:k + self.batch_size] for k in range(0, len(g), self.batch_size)]
        return [out[j] for j in torch.randperm(len(out)).tolist()] if self.shuffle else out

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        return sum(-(-len(g) // self.batch_size) for g in self.groups)


class RecordingBatchSampler(Sampler):
    """v26 (card 2026-12-25-hidden-adasn): batches of whole groups, `per` windows of one recording each, one montage per batch, so a hidden AdaSN can measure a recording. An epoch has about `windows` windows (what the plain batches
    of the tiny corpus have); the recordings take turns, everyone once before anyone twice. Yields (window, seed): a group's seed gives all its windows the same donors. shuffle=False: the same recordings, windows and seeds every time."""
    def __init__(self, dataset, batch_size, shuffle, per, windows):
        assert batch_size % per == 0, 'preprocess_params.recording_windows must divide the batch size'
        bd = dataset.base_dataset; rows: Dict[int, List[int]] = {}
        for i in range(len(bd)): rows.setdefault(int(bd.trial_to_coords_idx[i]), []).append(i)
        self.rows = {r: v for r, v in rows.items() if len(v) >= per}; self.key = {r: tuple(bd.all_valid_channels[r].nonzero().flatten().tolist()) for r in self.rows}
        self.batch, self.per, self.shuffle, self.n = batch_size, per, shuffle, max(1, min(len(self.rows), windows // per)); self.queue: List[int] = []; self.skipped = len(rows) - len(self.rows)

    def _next(self):
        recs = list(self.rows)
        if not self.shuffle: return [recs[int(j)] for j in torch.linspace(0, len(recs) - 1, self.n).round().long().unique()]
        if len(self.queue) < self.n: self.queue += [recs[j] for j in torch.randperm(len(recs)).tolist()]
        out, self.queue = self.queue[:self.n], self.queue[self.n:]; return list(dict.fromkeys(out))      # a recording at the seam of two rounds counts once

    def __iter__(self):
        by: Dict[tuple, List[int]] = {}; g = self.batch // self.per; out = []
        for r in self._next(): by.setdefault(self.key[r], []).append(r)
        for v in by.values():
            for k in range(0, len(v), g):
                b = []
                for r in v[k:k + g]: w = self.rows[r]; w = [w[j] for j in (torch.randperm(len(w)).tolist() if self.shuffle else range(len(w)))[:self.per]]; seed = int(torch.randint(2 ** 31, (1,))) if self.shuffle else r; b += [(i, seed) for i in w]
                out.append(b)
        return iter([out[j] for j in torch.randperm(len(out)).tolist()] if self.shuffle else out)

    def __len__(self): return -(-self.n * self.per // self.batch)


class FinetuneDataset(Dataset):
    """
    Wraps EEGDataset for supervised finetuning and trial-level inspection.
    Preserves original trial boundaries and labels.
    Yields: (x, coords, label, valid_channels, valid_length)
      x:              [C, T]
      coords:         [C, 3]
      label:          scalar
      valid_channels: [C] bool, True = real (not zero-padded) channel
      valid_length:   scalar int, real (non-padded) time length
    """
    def __init__(self, base_dataset: 'EEGDataset'):
        self.base_dataset = base_dataset
        n_classes = len(set(base_dataset.labels.tolist()))
        print(f"Initializing FinetuneDataset: {len(base_dataset)} trials, {n_classes} classes, shape {tuple(base_dataset.data.shape[1:])}.")

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        x, label = self.base_dataset[index]
        task_idx = self.base_dataset.trial_to_coords_idx[index]
        coords = self.base_dataset.all_coords[task_idx]
        valid_channels = self.base_dataset.all_valid_channels[task_idx]
        valid_length = self.base_dataset.all_valid_length[task_idx]
        return x, coords, label, valid_channels, valid_length
