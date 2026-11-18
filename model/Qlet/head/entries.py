"""Head entry types: one class per features[] name (ENTRY_TYPES). An entry owns its validation (check), its feature width (dim), whether it needs the trial length in patches (needs_patches) and its forward. `source` says what it reads: 'atom' = the spatially mixed qlet gains a [B, N', K, S]; 'raw' = the spatially mixed raw patches [B, K, N', L]; 'latent' = z. `e` is the entry's effective config (config._entry_cfg). Parameter/buffer names and construction order are what saved heads were trained with: keep them when changing a class. A new head feature = one class + one ENTRY_TYPES line."""
import torch
import torch.nn as nn

from model.Qlet.patches import overlap_add_patches
from model.Qlet.head.pooling import _window_patches, _time_pool, _window, _pooled_dim


BANDS = ((8.0, 13.0), (13.0, 30.0))   # mu, beta


class _Entry(nn.Module):
    source = 'atom'
    gates_input = False          # True: the head's qlet gate multiplies this entry's a input (its qlet axis is mixed inside); False: it multiplies the entry's output columns that belong to one qlet (qlet_columns)

    @staticmethod
    def qlet_columns(e, K):
        """-> LongTensor [dim]: the qlet each output column belongs to, or None when the columns are not per qlet."""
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


class AtomPowerEntry(_Entry):
    """log of time-pooled a^2 per qlet (induced activity)."""
    def __init__(self, e):
        super().__init__(e)
        self.time = _time_pool(e, e['num_atoms'])

    @staticmethod
    def dim(e, K):
        return _pooled_dim(e, K, e['num_atoms'])

    @staticmethod
    def qlet_columns(e, K):                                      # flatten of [B, (N',) K, S]: the qlet is the fastest axis
        return torch.arange(_pooled_dim(e, K, e['num_atoms'])) % e['num_atoms']

    def forward(self, a):
        a = _window(self.e, a)
        return torch.log(self.time(a.pow(2)) + 1e-12).flatten(1)


class SignedWindowEntry(AtomPowerEntry):
    """signed_window: the signed branch built like atom_power (2026-11-17, the user: mirror the power branch's choices): spatially
    mixed a kept signed -> one learned softmax time window per qlet (time_pool / time_rank as atom_power) -> no square, no log.
    No qlet mix (signed_a's atom_rank): one value per virtual channel and qlet, so the qlet x time map is the window itself. A
    softmax window is a positive average: it reads one span's amplitude and polarity, not a difference between two times."""
    def forward(self, a):
        a = _window(self.e, a)
        return self.time(a).flatten(1)


class AtomPowerSmoothEntry(AtomPowerEntry):
    """atom_power with smoothing: a^2 swings between 0 and the full amplitude as the phase moves through
    a patch, so before the log it is (1) mixed across qlets by a learned non-negative matrix (columns sum to 1, init near
    identity: neighbouring-frequency qlets pool) and (2) averaged over the
    patch and its two neighbours (patches overlap by half). Same width as atom_power."""
    def __init__(self, e):
        super().__init__(e)
        S = e['num_atoms']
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
    """signed_a: the signed, phase-locked counterpart of atom_power. Fully linear and factored: spatially mixed a (kept
    signed, so polarity survives) -> learned qlet pooling S -> atom_rank -> learned time filters N' -> time_rank (init: flat
    average + small noise). A free linear readout on raw a would be the same function class but ~10^4 weights per class;
    the factoring is the regularisation. Carries evoked / phase-locked content only: induced (random-phase) power averages
    out, pair it with atom_power for that. -> [B, K * atom_rank * time_rank]."""
    gates_input = True

    def __init__(self, e):
        super().__init__(e)
        M, R, N = int(e['atom_rank']), int(e['time_rank']), e['num_patches']
        self.atom = nn.Linear(e['num_atoms'], M, bias=False)
        self.q = nn.Parameter(torch.full((R, N), 1.0 / N) + torch.randn(R, N) * 0.02)

    @staticmethod
    def check(e):
        if int(e['atom_rank']) < 1 or int(e['time_rank']) < 1:
            raise ValueError("features entry 'signed_a' requires atom_rank >= 1 and time_rank >= 1")

    @staticmethod
    def needs_patches(e):
        return True

    @staticmethod
    def dim(e, K):
        return K * int(e['atom_rank']) * int(e['time_rank'])

    def forward(self, a):
        return torch.einsum('rn,bnkm->bkmr', self.q, self.atom(a)).flatten(1)


def _latent_proj(e, m):
    """z's D -> m projection. latent_proj 'learned': trained with the head. 'pca': frozen here, set
    by train_finetune.py's run_one to the top-m principal axes of the run's TRAINING-trial z
    (no trained parameters, like the qlet head's fixed templates)."""
    if e['latent_proj'] not in ('learned', 'pca'):
        raise ValueError(f"latent_proj must be learned|pca, got {e['latent_proj']!r}")
    proj = nn.Linear(e['latent_dim'], m, bias=False)
    proj.weight.requires_grad_(e['latent_proj'] == 'learned')
    return proj


class LatentSignedEntry(_Entry):
    """The signed_a pipeline on z: learned projection D -> 2 * atom_rank (twice signed_a's atom_rank: the width of the a, b head this entry was tuned against), learned time filters -> time_rank."""
    source = 'latent'

    def __init__(self, e):
        super().__init__(e)
        M, R, N = 2 * int(e['atom_rank']), int(e['time_rank']), e['num_patches']
        self.proj = _latent_proj(e, M)
        self.q = nn.Parameter(torch.full((R, N), 1.0 / N) + torch.randn(R, N) * 0.02)

    check = SignedAEntry.check
    needs_patches = SignedAEntry.needs_patches

    @staticmethod
    def dim(e, K):
        return 2 * SignedAEntry.dim(e, K)

    def forward(self, z):
        return torch.einsum('rn,bnkm->bkmr', self.q, self.proj(z)).flatten(1)


ENTRY_TYPES = {'atom_power': AtomPowerEntry, 'atom_power_smooth': AtomPowerSmoothEntry, 'signed_a': SignedAEntry, 'signed_window': SignedWindowEntry, 'latent_signed': LatentSignedEntry,
               'raw_band': RawBandEntry, 'raw_signal': RawSignalEntry}


FEATURES_ALL = tuple(ENTRY_TYPES)
