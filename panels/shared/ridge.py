"""Closed-form probe pieces shared by the ridge-probe panels (ridge_probe, layer_probe, atom_vs_raw, coord_robustness): the Compass cells, the
alpha grid and the PCA of the latent z."""
import numpy as np
import torch


DATASETS = (('BNCI2014004', 'mi_loso'), ('BNCI2014001', 'mi_loso'), ('BNCI2014008', 'p300_loso'))


ALPHAS = np.logspace(-1, 5, 7)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'          # loso_scores' ridge (ridge_gpu; the same solver runs on the CPU)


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
    scale) or 'ab' (the cached signed qlet gains a). The qlet bank's hidden-map features (atom_hidden, atom_hidden_rms) were
    removed 2026-11-04 with the qlet bank."""
    z = data.z.float()
    if feature == 'z':
        return z
    if feature == 'ab':
        return data.amp.float()
    assert feature == 'ln_z', feature
    bank = _atom_bank(checkpoint)
    with torch.no_grad():
        return torch.cat([bank.input_norm(c) for c in z.split(256)])


def loso_cell(config, checkpoint, ds, proto):
    """A Compass loso cell on a finetune dataset -> (config with the protocol applied, dataset args, sessions used, subjects)."""
    import copy
    import json
    from model.Qlet.finetune.protocol import apply_protocol
    ds_args = {'dataset_path': f'datas/finetune/{ds}', 'subject_to_use': ['all'], 'channels_to_use': ['all']}
    cfg = copy.deepcopy(config)
    cfg['dataset_params']['finetune'] = {ds: ds_args}
    cfg['training_params']['finetune'] = {'pretrained_checkpoint': checkpoint, 'protocol': proto,
                                          'split': {'type': 'loso'}}
    cfg['model_params'].setdefault('Qlet', {}).setdefault('finetune', {})
    cfg = apply_protocol(cfg)
    sessions = cfg['training_params']['finetune']['split'].get('sessions')
    subs = list(json.load(open(f"{ds_args['dataset_path']}/metadata.json"))['data_structure'])
    return cfg, ds_args, sessions, subs


def loso_scores(z, y, subj, keep, subs, n_pca):
    """Tokens z [T, N', Cv, D] (torch), labels y, subject per trial, trials kept (sessions) -> {subject: balanced accuracy}: per held-out
    subject, PCA of the training trials' tokens (D -> n_pca), flatten, standardise on the training trials, ridge classifier."""
    from sklearn.metrics import balanced_accuracy_score
    from panels.shared.ridge_gpu import ridge_classify_cv
    T, Np, Cv, D = z.shape
    scores = {}
    for s in subs:
        tr, te = keep & (subj != int(s)), keep & (subj == int(s))
        mu, W = _pca_axes(z[torch.from_numpy(tr)].reshape(-1, D), n_pca)
        f = ((z - mu) @ W).reshape(T, -1).numpy()                                # [T, N' * Cv * n_pca]
        m, sd = f[tr].mean(0), f[tr].std(0) + 1e-6
        # alpha by leave-one-subject-out on the training subjects (the test is cross-subject; a
        # leave-one-trial-out choice rewards subject-specific fit)
        # = GridSearchCV(RidgeClassifier(class_weight='balanced'), alpha, LeaveOneGroupOut), solved in closed form on the GPU (ridge_gpu)
        pred, _ = ridge_classify_cv((f[tr] - m) / sd, y[tr], subj[tr], (f[te] - m) / sd, ALPHAS, DEVICE)
        scores[s] = float(balanced_accuracy_score(y[te], pred))
    return scores
