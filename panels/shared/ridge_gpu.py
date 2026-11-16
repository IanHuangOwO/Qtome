"""GridSearchCV(RidgeClassifier(class_weight='balanced'), {'alpha': alphas}, cv=LeaveOneGroupOut(), scoring='balanced_accuracy') on the
GPU, then the refit on all training rows and the test prediction: the same model as sklearn's, solved in closed form. One eigendecomposition
per fold serves every alpha (the kernel X X^T when rows <= features, else X^T X), float64. Class weights n / (k n_c) are recomputed on each
fit's own rows, as sklearn does; the intercept comes from the weighted centring. Ties between alphas go to the first, as GridSearchCV's.
_selfcheck() compares it with sklearn."""
import numpy as np
import torch


def _fit_predict(X, Y, w, Xv_list, alphas):
    """X [n, d], Y [n, k] (+-1 targets), w [n] -> for each Xv in Xv_list: scores [len(alphas), nv, k]."""
    sw = w / w.sum(); xo = sw @ X; yo = sw @ Y
    r = w.sqrt()[:, None]; Xs, Ys = (X - xo) * r, (Y - yo) * r
    a = torch.as_tensor(alphas, dtype=X.dtype, device=X.device)
    out = []
    if len(X) <= X.shape[1]:                                                       # dual: beta = Xs^T (K + aI)^-1 Ys
        s, U = torch.linalg.eigh(Xs @ Xs.T); UtY = U.T @ Ys                         # [n, k]
        for Xv in Xv_list:
            M = (Xv - xo) @ Xs.T @ U                                                # [nv, n]
            out.append(torch.einsum('vn,an,nk->avk', M, 1 / (s[None] + a[:, None]), UtY) + yo)
    else:                                                                          # primal: beta = (Xs^T Xs + aI)^-1 Xs^T Ys
        s, V = torch.linalg.eigh(Xs.T @ Xs); VtXY = V.T @ (Xs.T @ Ys)               # [d, k]
        for Xv in Xv_list:
            M = (Xv - xo) @ V
            out.append(torch.einsum('vd,ad,dk->avk', M, 1 / (s[None] + a[:, None]), VtXY) + yo)
    return out


def _targets(y, classes):
    """-> +-1 targets [n, k] (one column for two classes, as LabelBinarizer) and the per-row balanced weights."""
    idx = np.searchsorted(classes, y); k = len(classes)
    Y = -np.ones((len(y), 1 if k == 2 else k)); Y[np.arange(len(y)), 0 if k == 2 else idx] = 1
    if k == 2:
        Y[:, 0] = np.where(idx == 1, 1, -1)
    cnt = np.bincount(idx, minlength=k); w = len(y) / (k * cnt[idx])
    return Y, w


def _decide(S, classes):
    return classes[(S[..., 0] > 0).long().cpu().numpy()] if S.shape[-1] == 1 else classes[S.argmax(-1).cpu().numpy()]


def _bacc(y, p):
    c = np.unique(y); return float(np.mean([(p[y == k] == k).mean() for k in c]))


def ridge_classify_cv(Xtr, ytr, groups, Xte, alphas, device='cuda'):
    """-> (predictions for Xte, chosen alpha)."""
    T = lambda v: torch.as_tensor(v, dtype=torch.float64, device=device)
    X, Xt = T(Xtr), T(Xte)
    score = np.zeros(len(alphas)); G = np.unique(groups)
    for g in G:
        tr, va = groups != g, groups == g
        cl = np.unique(ytr[tr]); Y, w = _targets(ytr[tr], cl)
        S = _fit_predict(X[torch.from_numpy(tr)], T(Y), T(w), [X[torch.from_numpy(va)]], alphas)[0]
        score += [_bacc(ytr[va], _decide(S[i], cl)) for i in range(len(alphas))]
    best = int(np.argmax(score))                                                   # first of ties, as GridSearchCV
    cl = np.unique(ytr); Y, w = _targets(ytr, cl)
    S = _fit_predict(X, T(Y), T(w), [Xt], [alphas[best]])[0][0]
    return _decide(S, cl), alphas[best]


def _selfcheck(device='cuda'):
    from sklearn.linear_model import RidgeClassifier
    from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
    rng = np.random.default_rng(0); alphas = np.logspace(-2, 4, 7)
    for n, d, k in ((300, 500, 2), (300, 100, 4), (240, 240, 3)):
        X = rng.normal(size=(n, d)); y = rng.integers(0, k, n); X[:, :3] += y[:, None] * 0.4; g = np.repeat(np.arange(6), n // 6)
        y[:20] = 0                                                                 # unbalanced classes
        tr = g != 5
        sk = GridSearchCV(RidgeClassifier(class_weight='balanced'), {'alpha': alphas}, cv=LeaveOneGroupOut(), scoring='balanced_accuracy').fit(X[tr], y[tr], groups=g[tr])
        p, a = ridge_classify_cv(X[tr], y[tr], g[tr], X[~tr], alphas, device)
        assert a == sk.best_params_['alpha'], (n, d, k, a, sk.best_params_)
        assert np.array_equal(p, sk.predict(X[~tr])), (n, d, k, (p != sk.predict(X[~tr])).sum())
    print('ridge_gpu: matches sklearn (alpha and every prediction)')


if __name__ == '__main__':
    _selfcheck()
