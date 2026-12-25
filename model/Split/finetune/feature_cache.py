"""Choir-amplitude cache for the frozen backbone (CLI: cache_feature.py).

The backbone never changes during finetuning, so its tune amplitudes are computed once per
(checkpoint, dataset, preprocessing) and stored next to the backbone:
    <backbone run folder>/feature_cache/<dataset>/<key>/<subject>.npz
Only tune features use it (TuneExtractor output); raw features never touch the backbone. The key hashes the
checkpoint, build_config, the code that computes the codes (_CODE_FILES) and the data fingerprint."""
import os
import json
import hashlib
import re

import numpy as np
import torch
from torch.utils.data import Dataset

from IO.channels import get_standard_coords
from IO.dataset import apply_spectral, build_dataset_from_config, reference_colour, spectral_gain
from IO.preprocessing import cache_suffix, num_patches, slice_patches
from model.Split.head.extractor import TuneExtractor
from model.factory import build_from_checkpoint
from IO.config import legacy_ckpt


def _fingerprint(path):
    """[size, mtime_ns] of a file, or None if missing."""
    if not os.path.exists(path):
        return None
    st = os.stat(path)
    return [st.st_size, st.st_mtime_ns]


def _mne_version():
    try:
        import mne
        return mne.__version__ if get_standard_coords('Cz') is not None else 'installed-but-unusable'
    except ImportError:
        return 'none'   # coordinates fall back to the flat metadata polar values


_CODE_FILES = ('model/Split/backbone.py', 'model/Split/patches.py', 'model/Split/embeddings.py', 'model/Split/ffn.py',
               'model/Split/encoder.py', 'model/Split/source_bank.py', 'model/Split/head/extractor.py',
               'model/Split/finetune/feature_cache.py', 'model/Split/plugin.py', 'model/Split/band_map.py', 'model/Split/adasn.py', 'IO/style_swap.py', 'IO/dataset.py')


def _code_hash():
    """Any edit to the code that computes the codes gives a new cache folder (a stale cache is
    silently wrong; a rebuild costs minutes)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    h = hashlib.sha1()
    for f in _CODE_FILES:
        h.update(open(os.path.join(root, f), 'rb').read())
    return h.hexdigest()[:12]


def cache_key(config, dataset_name, checkpoint_path, latent=False, build_config=None):
    """Folder key: everything that changes the amplitudes of a given subject file."""
    ds_args = config['dataset_params']['finetune'][dataset_name]
    parts = dict(
        ckpt=[os.path.basename(checkpoint_path), *_fingerprint(checkpoint_path)],
        preprocess=config.get('preprocess_params', {}),
        dataset={k: v for k, v in ds_args.items() if k != 'subject_to_use'},
        metadata=_fingerprint(os.path.join(ds_args['dataset_path'], 'metadata.json')),
        montages=_fingerprint(os.path.join('configs', 'montages.json')),
        mne=_mne_version(),
        build=build_config,
        code=_code_hash(),
    )
    if latent:   # z is stored too (latent_* head entries); a separate folder per z source
        parts['latent'] = True if latent in (True, 'output') else latent
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


def transform_coords(coords, kind, seed=0):
    """Evaluation-only coordinate transforms, coords [..., C, 3] in metres:
    'jitter_<k>mm' moves every channel by an independent Gaussian offset (sigma per axis k / sqrt(3): mean
    displacement ~k mm) and projects it back to its distance from the head centre; 'mirror' swaps left and right
    (x -> -x). Seeded, so a recording gets the same offsets every time."""
    if kind == 'mirror':
        return coords * torch.tensor([-1.0, 1.0, 1.0], dtype=coords.dtype)
    m = re.fullmatch(r'jitter_(\d+(?:\.\d+)?)mm', kind)
    assert m, f'unknown coords_transform {kind!r}'
    g = torch.Generator().manual_seed(int(seed))
    off = torch.randn(coords.shape, generator=g, dtype=torch.float64) * (float(m.group(1)) / 1000 / 3 ** 0.5)
    r = coords.double().norm(dim=-1, keepdim=True)
    moved = coords.double() + off
    return (moved * r / moved.norm(dim=-1, keepdim=True).clamp_min(1e-9)).to(coords.dtype)


def _data_path(config, dataset_name, subject):
    pp = config['preprocess_params']
    suffix = cache_suffix(pp['sample_freq'], pp['bandpass_filter'],
                          pp.get('pre_event_seconds', 0.0), pp.get('post_event_seconds', 0.0))
    return os.path.join(config['dataset_params']['finetune'][dataset_name]['dataset_path'],
                        'cache', f"{subject}_{suffix}.npz")


def _is_current(path, data_fp):
    """True if the stored subject file exists and was built from the current compiled data file."""
    if not os.path.exists(path):
        return False
    try:
        with np.load(path) as z:
            return json.loads(str(z['meta']))['data'] == data_fp
    except Exception:
        return False


def euclidean_align(x, valid, vlen, colour=None):
    """Euclidean alignment (He and Wu 2019) of one subject's trials x [n, C, T] (already normalised): the real channels and length whitened by
    the subject's mean channel covariance R (x' = R^-1/2 x), then each trial z-scored again over its real channels and samples. colour [k, k]
    (k real channels): re-coloured instead, x' = colour R^-1/2 x (align 'rc', card 2026-12-10-spectral-at-use)."""
    v = x[:, valid, :vlen].double()
    R = torch.einsum('nct,ndt->cd', v, v) / (len(v) * vlen)
    ev, V = torch.linalg.eigh(R)
    W = (V / ev.clamp_min(1e-10 * ev.max()).sqrt()) @ V.T
    v = torch.einsum('cd,ndt->nct', W if colour is None else torch.as_tensor(colour, dtype=W.dtype) @ W, v)
    return _rezscore(x, v, valid, vlen)


def _rezscore(x, v, valid, vlen):
    v = (v - v.mean((1, 2), keepdim=True)) / (v.std((1, 2), keepdim=True) + 1e-8)
    out = x.clone()
    out[:, valid, :vlen] = v.float()
    return out


def spectral_align(x, valid, vlen, fs):
    """The spectral style step of card 2026-12-10-style-content-decoder at use: each real channel's 8-band shape over the subject's trials taken
    to the corpus reference (IO.dataset spectral_gain / apply_spectral), then each trial z-scored again."""
    v = x[:, valid, :vlen].double()
    return _rezscore(x, apply_spectral(v, spectral_gain(v, fs), fs), valid, vlen)


BAND_EDGES = ((0.5, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45), (45, 95))
GLOBAL_REF = 'docs/files/2026-12-16-split-style-perturbation/global_ref.npz'   # the median corpus CMN shape, log power at 1-95 Hz


def band_align(x, valid, vlen, fs, global_shape=False):
    """Per-band Euclidean alignment (card 2026-12-16-split-content-style-rethink, fingerprints step 5): each band of the real channels
    (zero-phase Butterworth, BAND_EDGES) whitened by the subject's own mean band covariance, bands summed, each trial z-scored again.
    Every band leaves with unit power per channel (a flat staircase spectrum); global_shape scales band b by the square root of the global
    reference's power in it (sum of exp(shape) over its 1 Hz bins), so the spectrum follows that shape at band resolution."""
    from scipy.signal import butter, sosfiltfilt
    v = x[:, valid, :vlen].double().numpy(); y = np.zeros_like(v)
    g = np.exp(np.load(GLOBAL_REF)['shape']) if global_shape else None          # [95]: 1 .. 95 Hz
    for lo, hi in BAND_EDGES:
        vb = sosfiltfilt(butter(4, (lo, hi), 'bandpass', fs=fs, output='sos'), v, axis=-1)
        C = np.einsum('nct,ndt->cd', vb, vb) / (len(vb) * vlen); ev, V = np.linalg.eigh(C)
        W = (V / np.sqrt(np.clip(ev, 1e-10 * ev.max(), None))) @ V.T
        if g is not None:
            f = np.arange(1, 96); W = W * np.sqrt(g[(f >= lo) & (f < hi)].sum())
        y += np.einsum('cd,ndt->nct', W, vb)
    return _rezscore(x, torch.from_numpy(y), valid, vlen)


def ea_band_partial(x, valid, vlen, fs, alpha):
    """Broadband Euclidean alignment, then a partial per-band spatial correction (card 2026-12-16-split-content-style-rethink, fingerprints
    step 6): with v the whitened trials and v_b its band b (BAND_EDGES), C_b the subject's mean covariance of v_b over its mean power tau_b,
    y = v + sum_b (C_b^(-alpha/2) - I) v_b, each trial z-scored again. The band powers stay as Euclidean alignment leaves them; alpha 0 is
    Euclidean alignment, alpha 1 whitens each band's spatial shape fully."""
    from scipy.signal import butter, sosfiltfilt
    v = x[:, valid, :vlen].double()
    R = torch.einsum('nct,ndt->cd', v, v) / (len(v) * vlen); ev, V = torch.linalg.eigh(R)
    v = torch.einsum('cd,ndt->nct', (V / ev.clamp_min(1e-10 * ev.max()).sqrt()) @ V.T, v).numpy(); y = v.copy()
    for lo, hi in BAND_EDGES:
        vb = sosfiltfilt(butter(4, (lo, hi), 'bandpass', fs=fs, output='sos'), v, axis=-1)
        C = np.einsum('nct,ndt->cd', vb, vb) / (len(vb) * vlen); C = C / (np.trace(C) / len(C)); e, U = np.linalg.eigh(C)
        y += np.einsum('cd,ndt->nct', (U * np.clip(e, 1e-10 * e.max(), None) ** (-alpha / 2)) @ U.T - np.eye(len(C)), vb)
    return _rezscore(x, torch.from_numpy(y), valid, vlen)


ALIGNS = ('ea', 'rc', 'spec', 'ea_spec', 'band_ea', 'band_ea_g', 'ea_bandp25', 'ea_bandp50', 'ea_bandp100')   # rc = EA then the reference colour (C's input at use); spec = spectral step only;
                                                                   # band_ea(_g) = per-band Euclidean alignment (flat / global-shape staircase);
                                                                   # ea_bandp<100 alpha> = Euclidean alignment + partial per-band spatial correction


def _selfcheck_align():
    g = torch.Generator().manual_seed(0); x = torch.randn(40, 5, 300, generator=g); x[:, 0] *= 4; x[:, 1] += 0.5 * x[:, 0]
    valid = torch.tensor([True] * 4 + [False]); y = euclidean_align(x, valid, 300)
    R = torch.einsum('nct,ndt->cd', y[:, :4], y[:, :4]) / (40 * 300)
    assert torch.allclose(R / R.diagonal().mean(), torch.eye(4), atol=0.05) and torch.equal(y[:, 4], x[:, 4])
    xb = torch.randn(40, 5, 800, generator=g); xb[:, 1] += 0.8 * xb[:, 0]; yb = band_align(xb, valid, 800, 200)
    from scipy.signal import butter, sosfiltfilt
    v = sosfiltfilt(butter(4, (8, 13), 'bandpass', fs=200, output='sos'), yb[:, :4].double().numpy(), axis=-1)
    C = np.einsum('nct,ndt->cd', v, v); C = C / np.diag(C).mean()
    assert np.abs(C - np.eye(4)).max() < 0.15 and torch.equal(yb[:, 4], xb[:, 4]), C   # each band leaves spatially white
    assert torch.allclose(ea_band_partial(xb, valid, 800, 200, 0.0), euclidean_align(xb, valid, 800), atol=1e-5)   # alpha 0 = Euclidean alignment


@torch.no_grad()
def _build_subject(config, dataset_name, subject, backbone, device, batch_size, path, latent=False):
    sub_cfg = json.loads(json.dumps(config))
    sub_cfg['dataset_params']['finetune'] = {
        dataset_name: {**config['dataset_params']['finetune'][dataset_name], 'subject_to_use': [subject]}}
    base = build_dataset_from_config(sub_cfg, mode='finetune').base_dataset
    ds_args = config['dataset_params']['finetune'][dataset_name]
    align = ds_args.get('align')
    if align:   # cards 2026-12-09-ea-loso-head, 2026-12-10-spectral-at-use; in the dataset dict, so cache_key separates it
        assert align in ALIGNS, f"unknown align {align!r}"
        va, vl = base.all_valid_channels[0], int(base.all_valid_length[0])
        if align in ('ea', 'ea_spec'):
            base.data = euclidean_align(base.data, va, vl)
        elif align == 'rc':
            base.data = euclidean_align(base.data, va, vl, colour=reference_colour(base.all_coords[0][va].double().numpy()))
        elif align in ('band_ea', 'band_ea_g'):
            base.data = band_align(base.data, va, vl, config['preprocess_params'].get('sample_freq', 200), global_shape=align == 'band_ea_g')
        elif align.startswith('ea_bandp'):
            base.data = ea_band_partial(base.data, va, vl, config['preprocess_params'].get('sample_freq', 200), int(align[8:]) / 100)
        if align.endswith('spec'):
            base.data = spectral_align(base.data, va, vl, config['preprocess_params'].get('sample_freq', 200))
    pp = config['preprocess_params']
    patch_len = pp.get('patch_length', 100)
    patch_stride = pp.get('patch_stride', patch_len)
    valid = base.all_valid_channels[0]
    coords, vlen = base.all_coords[0].clone(), int(base.all_valid_length[0])
    # dataset_params.finetune.<ds>.impute_missing_channels (experiment): keep every canonical
    # channel, missing ones filled in by the backbone (TuneExtractor impute_missing) at their
    # standard 10-10 position. Part of the dataset dict, so cache_key already separates it.
    impute = bool(config['dataset_params']['finetune'][dataset_name].get('impute_missing_channels'))
    if impute:
        for i in torch.nonzero(~valid).flatten().tolist():
            pos = get_standard_coords(base.channel_names[i])
            assert pos is not None, f"no standard position for {base.channel_names[i]}"
            coords[i] = torch.as_tensor(pos, dtype=coords.dtype)
    # dataset_params.finetune.<ds>.coords_transform (evaluation only): see transform_coords; in the dataset dict,
    # so cache_key separates it too.
    tf = config['dataset_params']['finetune'][dataset_name].get('coords_transform')
    if tf:
        coords = transform_coords(coords, tf, seed=int(subject))
    channel_idx = list(range(len(valid))) if impute else torch.nonzero(valid).flatten().tolist()
    extractor = TuneExtractor(backbone, channel_idx).to(device).eval()
    s_ch = S_slots = D_slots = rec = None
    if getattr(backbone, 'style_encoder', None) == 'swap':          # v17 (card 2026-12-22-split-v17-style-swap-training): the subject's complex
        from IO.dataset import burst_xspec, xspec_of                 # cross-spectrum (unlabelled trials) drives the removal step
        from IO.style_swap import unit_power
        vi = torch.nonzero(valid).flatten(); rec = np.zeros(len(base.data), np.int64)
        if pp.get('recording_level'):                            # one statistic per cap placement (card 2026-12-23-identity-levels), never per class file
            from IO.dataset import recordings_of
            with open(os.path.join(ds_args['dataset_path'], 'metadata.json')) as f:
                meta = json.load(f)['data_metadata']
            with np.load(_data_path(config, dataset_name, subject)) as z:
                rec = recordings_of(meta, z['session'])
            assert len(rec) == len(base.data), 'recording_level needs every trial of the file (no trial_fraction)'
            rec = np.unique(rec, return_inverse=True)[1]
        S_slots = torch.zeros(int(rec.max()) + 1, 96, len(valid), len(valid), dtype=torch.complex64)   # [recordings, 96, C, C]
        for k in range(len(S_slots)):
            S_slots[k][:, vi[:, None], vi] = torch.as_tensor(unit_power(xspec_of(base.data[torch.from_numpy(rec == k)][:, vi, :vlen].numpy(), pp.get('sample_freq', 200), True, pp.get('xspec_taper', True))), dtype=torch.complex64)
        if backbone.removal.rotate:                              # v21b: the burst covariance for the rotation
            D_slots = torch.zeros(len(S_slots), 45, len(valid), len(valid), dtype=torch.complex64)
            for k in range(len(D_slots)):
                D_slots[k][:, vi[:, None], vi] = torch.as_tensor(burst_xspec(base.data[torch.from_numpy(rec == k)][:, vi, :vlen].numpy(), pp.get('sample_freq', 200)), dtype=torch.complex64)
        rec = torch.from_numpy(rec)
    if getattr(backbone, 'style_encoder', None) == 'xspec_align':   # option 1b (card 2026-12-16-split-content-style-rethink): the subject's
        from IO.dataset import xspec_of                              # cross-spectrum (unlabelled trials) drives the learned alignment
        vi = torch.nonzero(valid).flatten()
        X = base.data[:, vi, :vlen].numpy()
        K = config['dataset_params']['finetune'][dataset_name].get('align_trials')   # diagnostic: S from K seeded random trials (cache_key has it)
        if K:
            X = X[np.random.default_rng(int(subject)).choice(len(X), min(int(K), len(X)), replace=False)]
        S = torch.as_tensor(xspec_of(X, pp.get('sample_freq', 200)), dtype=torch.float32)
        S_slots = torch.zeros(S.shape[0], len(valid), len(valid)); S_slots[:, vi[:, None], vi] = S
    if getattr(backbone, 'style_encoder', None) in ('xspec', 'xspec_film'):   # v15 (card 2026-12-15-split-v15-predicted-norm) / option 1 (card
        # 2026-12-16-split-style-perturbation): style from the subject's trials, unlabelled
        from IO.dataset import xspec_of, xspec_style, xspec_inputs
        vi = torch.nonzero(valid).flatten().numpy()
        S = xspec_of(base.data[:, vi, :vlen].numpy(), pp.get('sample_freq', 200))
        P, coh = xspec_style(S, np.ones(len(vi), bool), vi, len(valid))
        lp, ch = xspec_inputs(torch.as_tensor(P), torch.as_tensor(coh), valid.clone())
        # impute: a missing channel is a slot hidden at every patch, as in pretraining (no style input; its statistics from position and neighbours)
        slots = torch.ones_like(valid) if impute else valid
        with torch.no_grad():
            s_ch = backbone.style_enc(lp[None].to(device), ch[None].to(device), valid[None].to(device), coords[None].to(device),
                                      slots[None].to(device))[0]   # [1, C, d_s]
    out, zs = [], []; order, back, k = torch.arange(len(base.data)), None, 1
    if pp.get('context_patches'):
        from model.Split.head.extractor import trial_packs
        assert rec is not None and getattr(backbone, 'style_encoder', None) == 'swap', 'context_patches needs the trials\' recordings'
        order, back, k = trial_packs(rec, slice_patches(base.data[:1], patch_len, patch_stride)[0].shape[2], pp['context_patches']); batch_size = max(1, batch_size // k) * k
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]; by_rec = getattr(backbone, 'hidden_adasn', None) is not None
    if by_rec:                                                             # v26: a hidden AdaSN measures the batch: one recording per batch, in random order (sessions run class by class), no small rest
        assert rec is not None and not pp.get('context_patches'), "a hidden AdaSN needs the trials' recordings"
        batches = [q for r in range(int(rec.max()) + 1) for q in (lambda t: t[torch.from_numpy(np.random.default_rng(r).permutation(len(t)))].tensor_split(max(1, len(t) // batch_size)))(torch.nonzero(rec == r).flatten())]; back = torch.cat(batches).argsort()
    for ix in batches:
        x = base.data[ix]                    # [b, C, T]
        xp, _ = slice_patches(x, patch_len, patch_stride)                 # [b, C, N', L]
        b, P = xp.shape[0], xp.shape[2]
        if S_slots is not None:   # imputed slots: no signal, so W leaves them out (dead in the alignment); the backbone imputes them as before
            Sb, vb = (S_slots[None].expand(b, -1, -1, -1) if rec is None else S_slots[rec[ix]]).to(device), valid[None].expand(b, -1).to(device)
            xp = (backbone.removal(xp.to(device), Sb, vb, None, patch_stride, None if D_slots is None else D_slots[rec[ix]].to(device)) if S_slots.is_complex() else backbone.align(xp.to(device), Sb, vb))[0].cpu()
        amp = extractor(xp.to(device), coords.unsqueeze(0).expand(b, -1, -1).to(device),
                        torch.arange(P, device=device).unsqueeze(0).expand(b, P),
                        valid.unsqueeze(0).expand(b, -1).to(device), impute_missing=impute,
                        return_z=latent, pack=k, **({'S': Sb} if getattr(backbone, 'adasn', None) is not None else {}), block_hook=_film_hook(backbone, s_ch, valid, impute, device, xp.shape[0])
                        if getattr(backbone, 'style_encoder', None) == 'xspec_film' else _v15_hook(backbone, s_ch, xp, valid, impute, device))                                  # [b, N', Cv, S] fp32 (+ z)
        if latent:
            amp, z = amp
            zs.append(z.half().cpu())
        out.append(amp.cpu())
    amp = torch.cat(out); amp, zs = (amp, zs) if back is None else (amp[back], [torch.cat(zs)[back]] if zs else zs)
    if ds_args.get('subject_scale'):   # each channel x tune gain over its rms across the subject's trials and patches
        amp = amp / amp.float().pow(2).mean((0, 1), keepdim=True).sqrt().clamp_min(1e-8)
    if not torch.isfinite(amp).all() or amp.abs().max() >= 6e4:
        raise ValueError(f"subject {subject}: tune amplitudes are not finite or exceed the fp16 range "
                         f"(max abs {amp.abs().max().item():.3g})")
    data_fp = _fingerprint(_data_path(config, dataset_name, subject))
    # write-then-rename: parallel finetune runs on the same backbone/dataset share this folder,
    # and a reader must never see a half-written file
    tmp = f'{path}.{os.getpid()}.tmp.npz'
    extra = {'z': torch.cat(zs).numpy()} if latent else {}
    np.savez(tmp, **extra, amp=amp.half().numpy(), labels=base.labels.numpy().astype(np.int64),
             valid_length=np.full(len(amp), vlen, dtype=np.int64), channel_idx=np.asarray(channel_idx, dtype=np.int64),
             meta=np.array(json.dumps({'data': data_fp})))
    os.replace(tmp, path)
    return amp.shape


def _film_hook(backbone, s_ch, valid, impute, device, b):
    """Option 1 (xspec_film): the per-block FiLM of the recording's s_ch, as SplitPretrain.film_features applies it (padded channels untouched)."""
    vf = (torch.ones_like(valid) if impute else valid)[None, :, None, None].to(device)
    gb = [f(s_ch.expand(b, -1, -1))[:, :, None].chunk(2, -1) for f in backbone.block_film]
    return lambda i, h: h + (h * gb[i][0].to(h.dtype) + gb[i][1].to(h.dtype)) * vf.to(h.dtype)


def _v15_hook(backbone, s_ch, xp, valid, impute, device):
    """v15: the predicted normalisation after every FM block, every real token visible (no mask at use; imputed channels count as slots,
    not as visible); None for other backbones."""
    if s_ch is None:
        return None
    from model.Split.plugin import _predicted_norm
    b, C, P = xp.shape[:3]
    vc = (torch.ones_like(valid) if impute else valid)[None].expand(b, -1).to(device)
    vis = valid[None].expand(b, -1).to(device)[:, :, None] & (xp.abs().amax(dim=(1, 3)) > 0)[:, None, :].to(device)
    s = s_ch.expand(b, -1, -1)
    return lambda i, h: _predicted_norm(backbone.style_enc, s, h, vis, vc, i, None)[0]


def follow_backbone_normalization(config, build_config):
    """The inputs are normalised as the backbone was trained (build_config 'normalization', absent = 'trial'): set in
    config['preprocess_params'] before the dataset and the cache key read it; a run config that asks for another raises."""
    want = build_config.get('normalization', 'trial'); pp = config['preprocess_params']
    want = pp.get('input_override') or want   # test only: feed another input step than the backbone's (card 2026-12-14-split-raw-input)
    have = pp.get('normalization', want)
    if have != want:
        raise ValueError(f"preprocess_params.normalization {have!r} but the backbone was trained with {want!r}")
    if want == 'trial':
        pp.pop('normalization', None)   # absent = trial: the cache keys of every earlier backbone stay as they were
    else:
        pp['normalization'] = want
    if build_config.get('recording_level'):   # S(f) per session, as pretrained; an older backbone reads it only when the run config asks (a test)
        pp['recording_level'] = True
    if build_config.get('context_patches'):   # v22b: several trials of a recording per input (head/extractor.py trial_packs)
        pp['context_patches'] = build_config['context_patches']
    if build_config.get('xspec_taper') is False:
        pp['xspec_taper'] = False


def get_tune_cache(config, dataset_name, subjects, batch_size=64, latent=False):
    """Build any missing or stale per-subject file and return the cache folder. Always extracted on the GPU, whatever
    device the caller trains on: CPU and GPU codes differ in the last bits, which moved closed-form few-shot results by
    0.1-0.4 points depending on which job built the cache first (found 2026-10-06; the key does not record the device)."""
    if not torch.cuda.is_available():
        raise RuntimeError('the tune cache is built on the GPU only (CPU codes differ slightly); no CUDA device found')
    device = 'cuda'
    ckpt = config['training_params']['finetune']['pretrained_checkpoint']
    ckpt_dict = legacy_ckpt(torch.load(ckpt, map_location='cpu', weights_only=False))
    backbone = build_from_checkpoint(ckpt_dict).to(device).eval()
    follow_backbone_normalization(config, ckpt_dict['build_config'])
    for p in backbone.parameters():
        p.requires_grad_(False)
    run_dir = os.path.dirname(os.path.dirname(ckpt))
    folder = os.path.join(run_dir, 'feature_cache', dataset_name, cache_key(config, dataset_name, ckpt, latent, ckpt_dict['build_config']))
    os.makedirs(folder, exist_ok=True)
    for sub in subjects:
        sub = str(sub)
        path = os.path.join(folder, f'{sub}.npz')
        if _is_current(path, _fingerprint(_data_path(config, dataset_name, sub))):
            continue
        shape = _build_subject(config, dataset_name, sub, backbone, device, batch_size, path, latent)
        print(f"  [feature_cache] built {dataset_name} subject {sub}: amp {tuple(shape)} -> {path}")
    return folder


class CachedTuneDataset(Dataset):
    """Choir amplitudes of the given subjects, in RAM. See the plan's Interfaces section."""
    def __init__(self, folder, subjects):
        parts = []
        for s in subjects:
            with np.load(os.path.join(folder, f'{s}.npz')) as z:
                parts.append({k: z[k] for k in ('amp', 'labels', 'valid_length', 'channel_idx', 'z') if k in z})
        for p in parts[1:]:
            assert np.array_equal(p['channel_idx'], parts[0]['channel_idx']), "subjects have different real-channel sets"
        self.amp = torch.from_numpy(np.concatenate([p['amp'] for p in parts]))
        if self.amp.dim() != 4:
            raise ValueError(f"cached tune amplitudes have shape {tuple(self.amp.shape)}: an [..., S, 2] cache from before the a-only bank (2026-11-10); delete the feature cache so it is rebuilt")
        self.labels = torch.from_numpy(np.concatenate([p['labels'] for p in parts])).long()
        self.valid_length = torch.from_numpy(np.concatenate([p['valid_length'] for p in parts])).long()
        self.subject_data = torch.cat([torch.full((len(p['labels']),), int(s), dtype=torch.long)
                                       for s, p in zip(subjects, parts)])
        self.channel_idx = parts[0]['channel_idx'].tolist()
        self.num_patches, self.num_channels, self.num_tunes = self.amp.shape[1], self.amp.shape[2], self.amp.shape[3]
        self.z = torch.from_numpy(np.concatenate([p['z'] for p in parts])) if 'z' in parts[0] else None   # [T, N', Cv, D]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.amp[i], self.labels[i], self.valid_length[i]


def subjects_of(ds_args):
    subs = ds_args['subject_to_use']
    if subs in (['all'], 'all'):
        with open(os.path.join(ds_args['dataset_path'], 'metadata.json'), encoding='utf-8') as f:
            ids = list(json.load(f)['data_structure'].keys())
        try:
            return sorted(ids, key=int)
        except ValueError:
            return sorted(ids)
    return [str(s) for s in subs]
