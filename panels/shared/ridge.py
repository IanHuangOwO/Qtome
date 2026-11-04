"""Closed-form probe pieces shared by the ridge-probe panels (ridge_probe, atom_vs_raw, coord_robustness): the Compass cells, the
alpha grid and the PCA of the latent z."""
import numpy as np
import torch


DATASETS = (('BNCI2014004', 'mi_loso'), ('BNCI2014001', 'mi_loso'), ('BNCI2014008', 'p300_loso'))


ALPHAS = np.logspace(-1, 5, 7)


def _pca_axes(tokens, n):
    """tokens [M, D] -> (mean [D], top-n principal axes [D, n]); eigh of the D x D covariance."""
    mu = tokens.mean(0)
    cov = (tokens - mu).T @ (tokens - mu) / max(len(tokens) - 1, 1)
    _, vecs = torch.linalg.eigh(cov.double())
    return mu, vecs[:, -n:].flip(1).to(tokens.dtype)


def _atom_bank(checkpoint):
    """The trained SourceBank of a pretrain checkpoint (rebuilt from its build_config)."""
    from model.factory import build_from_checkpoint
    return build_from_checkpoint(torch.load(checkpoint, map_location='cpu', weights_only=False)).atoms.eval()


def _features(feature, data, checkpoint):
    """The token features a probe reads [T, N', Cv, F]: 'z' (as cached), 'ln_z' (z after the bank's LayerNorm: z without its
    scale) or 'ab' (the cached signed qlet gains a, b). The qlet bank's hidden-map features (atom_hidden, atom_hidden_rms) were
    removed 2026-11-04 with the qlet bank."""
    z = data.z.float()
    if feature == 'z':
        return z
    if feature == 'ab':
        return data.amp.float().flatten(-2)
    assert feature == 'ln_z', feature
    bank = _atom_bank(checkpoint)
    with torch.no_grad():
        return torch.cat([bank.input_norm(c) for c in z.split(256)])
