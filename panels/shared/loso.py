"""Leave-one-subject-out LDA over per-subject features, for the denoiser_ica task and detection panels."""
import numpy as np


def loso(Fs, Ys, methods, rng, draws, Rfs=None, between=False):
    """Fs [subject] {method: features [N, F]}, Ys [subject] labels, Rfs [subject] [draw] features of the random-removed signal (a subject without removed components: its raw features) ->
    [subjects, methods, 2] = balanced accuracy and AUC (nan unless two classes) of an LDA trained on the other subjects and tested on the held-out one. Every subject's features are standardised over
    its own trials (no labels used). 'random-removed' = mean over the draws; 'shuffled labels' = the training labels permuted within each subject (the chance level).
    between (one label per subject, e.g. TUAB normal / abnormal): standardised with the training subjects' statistics instead (per-subject
    standardisation would erase the label), and 'shuffled labels' permutes the labels across subjects."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    S = len(Ys); out = np.full((S, len(methods), 2), np.nan)
    std = lambda f: (f - f.mean(0)) / (f.std(0) + 1e-9)

    def run(F, Ytr):
        F = F if between else [std(f) for f in F]; res = []
        for s in range(S):
            tr = [i for i in range(S) if i != s]; Xtr = np.concatenate([F[i] for i in tr]); Xte = F[s]
            if between:
                mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
            m = LDA(solver='lsqr', shrinkage='auto').fit(Xtr, np.concatenate([Ytr[i] for i in tr]))
            pred, prob = m.predict(Xte), m.predict_proba(Xte)
            res.append((balanced_accuracy_score(Ys[s], pred), roc_auc_score(Ys[s], prob[:, 1]) if prob.shape[1] == 2 else np.nan))
        return np.array(res)
    for j, m in enumerate(methods):
        if m == 'random-removed' and Rfs is not None:
            out[:, j] = np.mean([run([Rfs[s][d] for s in range(S)], Ys) for d in range(draws)], 0)
        elif m == 'shuffled labels':
            out[:, j] = np.mean([run([Fs[s]['raw'] for s in range(S)], ([np.full(len(Ys[s]), v) for s, v in enumerate(rng.permutation([y[0] for y in Ys]))] if between else [rng.permutation(y) for y in Ys])) for _ in range(draws)], 0)
        elif all(m in f for f in Fs):
            out[:, j] = run([f[m] for f in Fs], Ys)
    return out
