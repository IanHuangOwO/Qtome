"""subspace_affinity: cross-task subspace affinity (EEG-FM-Bench Fig. 4): per backbone parameter group, how much the tasks' dominant gradient
subspaces overlap -> subspace_affinity_<group>.png. Each task's probe-batch gradients (--probe-batches rows) are centred and reduced to a
--affinity-rank (default 6) PCA basis; the affinity of two tasks is the mean of the top singular values of U^T V (1 = the same subspace, 0 =
orthogonal), mean +- std over --probe-seeds repeats. Probe: panels/shared/gradient_probe.py."""
import numpy as np

from panels.shared.groups import own_figure, own_numbers
from panels.core.numbers import load_npz, save_npz
from panels.kit.matrix import matrix_row
from panels.shared import gradient_probe as gp

PRESETS = set()                                  # on request: heavy (backbone gradients of every finetune cell); numbers and figures stay with each backbone


def add_args(flags):
    gp.flags(flags)
    flags.add('--affinity-rank', type=int, default=6, help='PCA rank of every task\'s gradient subspace')


def pca_basis(g, rank):
    """g [batch, dim] -> [dim, rank] orthonormal basis of the top principal directions (rows centred)."""
    g = g - g.mean(0, keepdims=True)
    return np.linalg.svd(g, full_matrices=False)[2][:rank].T


def chance_affinity(batches, rank, dim, draws=200, seed=0):
    """Affinity of two unrelated gradient sets of the same shape (random Gaussian rows): the level that means no relation -> mean, 95th percentile."""
    rng = np.random.default_rng(seed)
    v = [np.linalg.svd(pca_basis(rng.standard_normal((batches, dim)), rank).T @ pca_basis(rng.standard_normal((batches, dim)), rank),
                       compute_uv=False).mean() for _ in range(draws)]
    return float(np.mean(v)), float(np.percentile(v, 95))


def affinity(ce, rank):
    """ce [task, seed, batch, group, dim] -> mean, std of the pairwise affinity, each [task, task, group]: between two tasks over the probe
    repeats; on the diagonal one task against itself (repeat against another repeat: the ceiling)."""
    T, R, K, G, _ = ce.shape
    rank = min(rank, K - 1)
    U = [[[pca_basis(ce[t, r, :, gi], rank) if np.isfinite(ce[t, r, :, gi]).all() else None for gi in range(G)] for r in range(R)] for t in range(T)]
    aff = lambda u, v: np.nan if u is None or v is None else np.linalg.svd(u.T @ v, compute_uv=False).mean()
    mean, std = np.full((T, T, G), np.nan), np.full((T, T, G), np.nan)
    for a in range(T):
        for b in range(T):
            for gi in range(G):
                v = ([aff(U[a][r][gi], U[b][r][gi]) for r in range(R)] if a != b
                     else [aff(U[a][r][gi], U[a][s][gi]) for r in range(R) for s in range(r + 1, R)])
                mean[a, b, gi], std[a, b, gi] = np.nanmean(v), np.nanstd(v)
    return mean, std


def shuffle_null(ce, rank, draws=40, seed=0):
    """-> [task, task, group]: the affinity of two random halves of the pooled gradients of a task pair (gp.pooled_halves), mean over the probe
    repeats and draws (symmetric; the diagonal is NaN)."""
    T, R, K, G, _ = ce.shape; rank = min(rank, K - 1); rng = np.random.default_rng(seed)
    out = np.full((T, T, G), np.nan)
    for a in range(T):
        for b in range(a + 1, T):
            v = []
            for r in range(R):
                for _ in range(draws):
                    x, y = gp.pooled_halves(ce, a, b, r, rng)
                    v.append([np.nan if not (np.isfinite(x[:, gi]).all() and np.isfinite(y[:, gi]).all()) else
                              np.linalg.svd(pca_basis(x[:, gi], rank).T @ pca_basis(y[:, gi], rank), compute_uv=False).mean() for gi in range(G)])
            out[a, b] = out[b, a] = np.nanmean(v, 0)
    return out


def top_share(ce, rank):
    """ce [task, seed, batch, group, dim] -> [task, group]: share of the centred gradients' variance inside the rank-`rank` basis (mean over the
    probe repeats). Isotropic gradients give rank / (batch - 1) (0.4 for 6 of 16 rows); close to 1 = the group's gradients are low-dimensional,
    so two rank-6 subspaces of it overlap more easily and the affinity is inflated."""
    T, R, K, G, _ = ce.shape
    out = np.full((T, G), np.nan)
    for t in range(T):
        for gi in range(G):
            v = []
            for r in range(R):
                g = ce[t, r, :, gi]
                if np.isfinite(g).all():
                    s = np.linalg.svd(g - g.mean(0, keepdims=True), compute_uv=False) ** 2
                    v.append(s[:rank].sum() / s.sum())
            out[t, gi] = np.mean(v) if v else np.nan
    return out


def compute(ctx):
    for g in ctx.groups:
        z = gp.gradients(ctx, g)
        mean, std = affinity(z['ce'], ctx.args.affinity_rank)
        rank = min(ctx.args.affinity_rank, z['ce'].shape[2] - 1)
        chance = chance_affinity(z['ce'].shape[2], rank, z['ce'].shape[-1])
        share = top_share(z['ce'], rank); null = shuffle_null(z['ce'], rank)
        save_npz(own_numbers(ctx, g, 'subspace_affinity.npz'), mean=mean, std=std, tasks=z['tasks'], groups=z['groups'],
                 rank=np.array(rank), chance=np.array(chance), share=share, null=null, batches=np.array(z['ce'].shape[2]))


def draw(ctx):
    for g in ctx.groups:
        z = load_npz(own_numbers(ctx, g, 'subspace_affinity.npz'))
        tasks, groups = [str(t) for t in z['tasks']], [str(x) for x in z['groups']]
        out = own_figure(ctx, g, 'subspace_affinity.png')
        matrix_row(out, [z['mean'][..., i] for i in range(len(groups))], [z['std'][..., i] for i in range(len(groups))], groups,
                   tasks, tasks, 0.0, 1.0, 'YlGnBu',
                   f'{g}: cross-task subspace affinity (rank-{int(z["rank"])} gradient subspaces, mean ± std over probe repeats)\n'
                   f'outlined diagonal = the same task on another probe repeat (ceiling); dashed on the colour bar = {float(z["chance"][0]):.3f}, '
                   f'unrelated subspaces (95th percentile {float(z["chance"][1]):.3f})', 'affinity', marks=(float(z['chance'][0]),), outline_diag=True,
                   note='How to read: each task\'s main gradient directions (a rank-6 basis) are compared across tasks: 0 = unrelated subspaces, 1 = the same subspace.\n'
                        'Cells near the diagonal value share about as much as a task does with itself; cells near the dashed line share nothing.')
        print(f'  -> {out}')
        if 'share' in z:
            draw_normalised(z, own_figure(ctx, g, 'subspace_affinity_normalised.png'), g)


def draw_normalised(z, out, g):
    """Cross-task affinity divided by the ceiling of the two tasks (sqrt of their same-task values), and the share of each group's gradient
    variance that the rank-6 basis holds: how much of the affinity is a property of the group being low-dimensional."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from panels.kit.matrix import annotated_matrix
    tasks, groups = [str(t) for t in z['tasks']], [str(x) for x in z['groups']]
    m = z['mean']; d = np.stack([np.diag(m[..., i]) for i in range(len(groups))], 1)          # [task, group] ceilings
    norm = m / np.sqrt(d[:, None, :] * d[None, :, :])
    null = z['null'] / np.sqrt(d[:, None, :] * d[None, :, :])
    G = len(groups); fig = plt.figure(figsize=(2.9 * G + 1.2, 10.4))
    gs = fig.add_gridspec(3, G, height_ratios=[1.25, 1.25, 1], hspace=0.6)
    for row, (mat, ttl) in enumerate(((norm, 'observed'), (null, 'null: random halves of the pooled gradients'))):
        for i in range(G):
            ax = fig.add_subplot(gs[row, i])
            im = annotated_matrix(ax, mat[..., i], None, tasks, tasks, 0.0, 1.0, 'YlGnBu', groups[i] if row == 0 else '', outline_diag=True)
            if i: ax.set_yticklabels([])
            elif row: ax.set_ylabel(ttl, fontsize=8)
    fig.colorbar(im, ax=fig.axes[:2 * G], fraction=0.015, pad=0.01, label='affinity / ceiling')
    off = ~np.eye(len(tasks), dtype=bool)
    print('  observed minus null (affinity / ceiling, mean over task pairs): ' + ', '.join(f'{groups[i]} {np.nanmean(norm[..., i][off] - null[..., i][off]):+.2f}' for i in range(G)))
    ax = fig.add_subplot(gs[2, :]); share = z['share']; x = np.arange(G)
    for t in range(len(tasks)):
        ax.scatter(x + (t - 1.5) * 0.12, share[t], s=26, label=tasks[t])
    ax.bar(x, np.nanmean(share, 0), width=0.5, color='#cccccc', zorder=0)
    ax.axhline(int(z['rank']) / (int(z['batches']) - 1), color='k', ls='--', lw=1)
    ax.text(G - 0.5, int(z['rank']) / (int(z['batches']) - 1) + 0.015, 'isotropic gradients', ha='right', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylim(0, 1.02); ax.legend(fontsize=7, ncol=4, loc='lower right')
    ax.set_ylabel(f'share of gradient variance\nin the rank-{int(z["rank"])} basis')
    fig.suptitle(f'{g}: cross-task affinity relative to its ceiling (top) and how low-dimensional each group\'s gradients are (bottom)', fontweight='bold')
    fig.text(0.5, 0.02, 'Top: 1 = tasks overlap as much as a task does with itself. Middle: what two random halves of the same pooled gradients overlap by (no task label): a group whose observed value is not above it shows no task structure. Bottom: near the dashed line the gradients fill the space evenly; near 1 the group has only a few gradient '
             'directions, so rank-6 subspaces overlap easily and a high affinity says less.', ha='center', fontsize=8, color='#333333')
    fig.savefig(out, dpi=130, bbox_inches='tight'); plt.close(fig); print(f'  -> {out}')
