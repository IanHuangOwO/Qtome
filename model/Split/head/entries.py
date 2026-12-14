"""Head entry types: one class per features[] name (ENTRY_TYPES). An entry owns its validation (check), its feature width (dim), whether it needs the trial length in patches (needs_patches) and its forward. `source` says what it reads: 'tune' = the spatially mixed tune gains a [B, N', K, S]; 'raw' = the spatially mixed raw patches [B, K, N', L]; 'latent' = z. `e` is the entry's effective config (config._entry_cfg). Parameter/buffer names and construction order are what saved heads were trained with: keep them when changing a class. A new head feature = one class + one ENTRY_TYPES line."""
import torch
import torch.nn as nn

from model.Split.patches import overlap_add_patches
from model.Split.head.pooling import _window_patches, _time_pool, _window, _pooled_dim


BANDS = ((8.0, 13.0), (13.0, 30.0))   # mu, beta


class _Entry(nn.Module):
    source = 'tune'
    gates_input = False          # True: the head's tune gate multiplies this entry's a input (its tune axis is mixed inside); False: it multiplies the entry's output columns that belong to one tune (tune_columns)

    @staticmethod
    def tune_columns(e, K):
        """-> LongTensor [dim]: the tune each output column belongs to, or None when the columns are not per tune."""
        return None

    def __init__(self, e):
        super().__init__()
        self.e = e

    @staticmethod
    def check(e):
        pass

    @staticmethod
    def needs_patches(e):
        return e['time_pool'] in ('learned', 'none')


class TunePowerEntry(_Entry):
    """log of time-pooled a^2 per tune (induced activity)."""
    def __init__(self, e):
        super().__init__(e)
        self.time = _time_pool(e, e['num_tunes'])

    @staticmethod
    def dim(e, K):
        return _pooled_dim(e, K, e['num_tunes'])

    @staticmethod
    def tune_columns(e, K):                                      # flatten of [B, (N',) K, S]: the tune is the fastest axis
        return torch.arange(_pooled_dim(e, K, e['num_tunes'])) % e['num_tunes']

    def forward(self, a):
        a = _window(self.e, a)
        return torch.log(self.time(a.pow(2)) + 1e-12).flatten(1)


class SignedWindowEntry(TunePowerEntry):
    """signed_window: the signed branch built like tune_power (2026-11-17, the user: mirror the power branch's choices): spatially
    mixed a kept signed -> one learned softmax time window per tune (time_pool / time_rank as tune_power) -> no square, no log.
    No tune mix (signed_a's tune_rank): one value per virtual channel and tune, so the tune x time map is the window itself. A
    softmax window is a positive average: it reads one span's amplitude and polarity, not a difference between two times."""
    def forward(self, a):
        a = _window(self.e, a)
        return self.time(a).flatten(1)


class TunePowerSmoothEntry(TunePowerEntry):
    """tune_power with smoothing: a^2 swings between 0 and the full amplitude as the phase moves through
    a patch, so before the log it is (1) mixed across tunes by a learned non-negative matrix (columns sum to 1, init near
    identity: neighbouring-frequency tunes pool) and (2) averaged over the
    patch and its two neighbours (patches overlap by half). Same width as tune_power."""
    def __init__(self, e):
        super().__init__(e)
        S = e['num_tunes']
        self.mix = nn.Parameter(-4.0 + 8.0 * torch.eye(S))

    def forward(self, a):
        a = _window(self.e, a)
        B, N, K, S = a.shape
        w = torch.nn.functional.softplus(self.mix); w = w / w.sum(0, keepdim=True)
        p = torch.einsum('bnks,st->bnkt', a.pow(2), w)
        p = p.permute(0, 2, 3, 1).reshape(B * K * S, 1, N)                       # patch axis last; B, K, S are adjacent
        p = torch.nn.functional.avg_pool1d(p, 3, 1, padding=1, count_include_pad=False)
        p = p.reshape(B, K, S, N).permute(0, 3, 1, 2)
        return torch.log(self.time(p) + 1e-12).flatten(1)


class RawBandEntry(_Entry):
    """FFT band power of the mixed raw patches: BANDS (mu, beta), or the entry's own `bands` = [[lo, hi], ...] in Hz."""
    source = 'raw'

    def __init__(self, e):
        super().__init__(e)
        self.bands = tuple(map(tuple, e.get('bands') or BANDS))
        self.time = _time_pool(e, len(self.bands))

    @staticmethod
    def dim(e, K):
        return _pooled_dim(e, K, len(e.get('bands') or BANDS))

    def forward(self, x):
        e = self.e
        if e['time_pool'] == 'window':
            x = x[:, :, _window_patches(e, x.shape[2], x.device)]
        sp = torch.fft.rfft(x, dim=-1).abs().pow(2)                                 # [B, K, N, bins]
        fr = torch.fft.rfftfreq(x.shape[-1], 1.0 / e['sample_freq']).to(sp.device)
        p = torch.stack([sp[..., (lo <= fr) & (fr < hi)].sum(-1) for lo, hi in self.bands], -1)  # [B, K, N, n_bands]
        return torch.log(self.time(p.permute(0, 2, 1, 3)) + 1e-12).flatten(1)


class RawSignalEntry(_Entry):
    """The mixed raw signal itself, overlap-added and average-pooled to ~20 Hz."""
    source = 'raw'

    def __init__(self, e):
        super().__init__(e)
        self.pool_k = max(1, round(e['sample_freq'] / 20))

    @staticmethod
    def check(e):
        if e['time_pool'] != 'none':
            raise ValueError(f"features entry 'raw_signal' requires effective time_pool='none', got {e['time_pool']!r}")

    @staticmethod
    def needs_patches(e):
        return True

    @staticmethod
    def dim(e, K):
        pool = max(1, round(e['sample_freq'] / 20))
        return K * (((e['num_patches'] - 1) * e['patch_stride'] + e['patch_len']) // pool)

    def forward(self, x):
        sig = overlap_add_patches(x, self.e['patch_stride'])
        return torch.nn.functional.avg_pool1d(sig, self.pool_k, self.pool_k).flatten(1)


class SignedAEntry(_Entry):
    """signed_a: the signed, phase-locked counterpart of tune_power. Fully linear and factored: spatially mixed a (kept
    signed, so polarity survives) -> learned tune pooling S -> tune_rank -> learned time filters N' -> time_rank (init: flat
    average + small noise). A free linear readout on raw a would be the same function class but ~10^4 weights per class;
    the factoring is the regularisation. Carries evoked / phase-locked content only: induced (random-phase) power averages
    out, pair it with tune_power for that. -> [B, K * tune_rank * time_rank]."""
    gates_input = True

    def __init__(self, e):
        super().__init__(e)
        M, R, N = int(e['tune_rank']), int(e['time_rank']), e['num_patches']
        self.tune = nn.Linear(e['num_tunes'], M, bias=False)
        self.q = nn.Parameter(torch.full((R, N), 1.0 / N) + torch.randn(R, N) * 0.02)

    @staticmethod
    def check(e):
        if int(e['tune_rank']) < 1 or int(e['time_rank']) < 1:
            raise ValueError("features entry 'signed_a' requires tune_rank >= 1 and time_rank >= 1")

    @staticmethod
    def needs_patches(e):
        return True

    @staticmethod
    def dim(e, K):
        return K * int(e['tune_rank']) * int(e['time_rank'])

    def forward(self, a):
        return torch.einsum('rn,bnkm->bkmr', self.q, self.tune(a)).flatten(1)


def _latent_proj(e, m):
    """z's D -> m projection. latent_proj 'learned': trained with the head. 'pca': frozen here, set
    by train_finetune.py's run_one to the top-m principal axes of the run's TRAINING-trial z
    (no trained parameters, like the tune head's fixed templates)."""
    if e['latent_proj'] not in ('learned', 'pca'):
        raise ValueError(f"latent_proj must be learned|pca, got {e['latent_proj']!r}")
    proj = nn.Linear(e['latent_dim'], m, bias=False)
    proj.weight.requires_grad_(e['latent_proj'] == 'learned')
    return proj


class LatentSignedEntry(_Entry):
    """The signed_a pipeline on z: learned projection D -> 2 * tune_rank (twice signed_a's tune_rank: the width of the a, b head this entry was tuned against), learned time filters -> time_rank."""
    source = 'latent'

    def __init__(self, e):
        super().__init__(e)
        M, R, N = 2 * int(e['tune_rank']), int(e['time_rank']), e['num_patches']
        self.proj = _latent_proj(e, M)
        self.q = nn.Parameter(torch.full((R, N), 1.0 / N) + torch.randn(R, N) * 0.02)

    check = SignedAEntry.check
    needs_patches = SignedAEntry.needs_patches

    @staticmethod
    def dim(e, K):
        return 2 * SignedAEntry.dim(e, K)

    def forward(self, z):
        return torch.einsum('rn,bnkm->bkmr', self.q, self.proj(z)).flatten(1)


class LatentLinearEntry(_Entry):
    """Strict linear probe input (user 2026-12-01): z of every channel and / or the channel-pooled z (mean over the channels), at every patch or as
    segment means over the patches, optionally a fixed per-token PCA of z; flattened, nothing learned before the readout. Use with spatial_k 0,
    dropout 0. Keys (2026-12-02, overfit study): z_parts 'both' | 'raw' | 'pooled'; z_segments 0 = every patch, n = n contiguous segment means;
    z_dim 0 = all D, m = PCA to m (needs latent_proj 'pca': fitted on the run's training trials, frozen)."""
    source = 'latent'

    def __init__(self, e):
        super().__init__(e)
        if e['z_parts'] not in ('both', 'raw', 'pooled'):
            raise ValueError(f"z_parts must be both|raw|pooled, got {e['z_parts']!r}")
        if e['z_dim']:
            if e['latent_proj'] != 'pca':
                raise ValueError("latent_linear z_dim > 0 needs latent_proj 'pca' (a learned projection is not a strict linear probe)")
            self.proj = _latent_proj(e, int(e['z_dim']))
        if int(e['z_segments']) > e['num_patches']:
            raise ValueError(f"latent_linear z_segments {e['z_segments']} > num_patches {e['num_patches']} (an empty segment's mean is NaN)")

    @staticmethod
    def needs_patches(e):
        return True

    @staticmethod
    def dim(e, K):
        n = int(e['z_segments']) or e['num_patches']; d = int(e['z_dim']) or e['latent_dim']
        return n * d * {'both': K + 1, 'raw': K, 'pooled': 1}[e['z_parts']]

    def forward(self, z):                                                    # z [B, N', K, D]
        if self.e['z_dim']:
            z = self.proj(z)                                                 # PCA per token (linear, so the pooled mean commutes with it)
        S = int(self.e['z_segments'])
        if S:
            z = torch.stack([c.mean(1) for c in torch.tensor_split(z, S, dim=1)], 1)      # [B, S, K, D]
        parts = {'raw': [z.flatten(1)], 'pooled': [z.mean(2).flatten(1)], 'both': [z.flatten(1), z.mean(2).flatten(1)]}[self.e['z_parts']]
        return torch.cat(parts, 1)


class LatentPowerEntry(_Entry):
    """tune_power's form on z (card 2026-12-10-z-filter-head): spatially mixed z [B, N', K, D] -> learned (or pca) projection D -> z_dim
    (0 = all D) -> square -> time pool (time_pool / time_rank as tune_power) -> log."""
    source = 'latent'

    def __init__(self, e):
        super().__init__(e)
        self.m = int(e['z_dim']) or e['latent_dim']
        if e['latent_proj'] == 'pca' and not e['z_dim']:
            raise ValueError("latent_power / latent_window with latent_proj 'pca' need z_dim > 0")
        if e['z_dim']:
            self.proj = _latent_proj(e, self.m)
        self.time = _time_pool(e, self.m)

    @staticmethod
    def dim(e, K):
        return _pooled_dim(e, K, int(e['z_dim']) or e['latent_dim'])

    def _z(self, z):
        return self.proj(_window(self.e, z)) if self.e['z_dim'] else _window(self.e, z)

    def forward(self, z):
        return torch.log(self.time(self._z(z).pow(2)) + 1e-12).flatten(1)


class LatentWindowEntry(LatentPowerEntry):
    """signed_window's form on z: the same projection and time pool, no square, no log."""
    def forward(self, z):
        return self.time(self._z(z)).flatten(1)


ENTRY_TYPES = {'tune_power': TunePowerEntry, 'tune_power_smooth': TunePowerSmoothEntry, 'signed_a': SignedAEntry, 'signed_window': SignedWindowEntry, 'latent_signed': LatentSignedEntry, 'latent_linear': LatentLinearEntry, 'latent_power': LatentPowerEntry, 'latent_window': LatentWindowEntry,
               'raw_band': RawBandEntry, 'raw_signal': RawSignalEntry}


FEATURES_ALL = tuple(ENTRY_TYPES)
