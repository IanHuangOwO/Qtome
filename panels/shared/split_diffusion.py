"""Shared by the split_swap and split_regen panels: a trained diffusion decoder (model/Split/diffusion.py) on its frozen Split backbone, and the
held-out-window helpers of the card 2026-12-12-split-diffusion (port of docs/files/2026-12-12-split-diffusion/diff_eval.py's functions).
A decoder lives in output/Split/<backbone>/<decoder>/last.pth; its own checkpoint names the backbone and the config it was trained with."""
import numpy as np
import torch

from IO.dataset import SPEC_EDGES, style_features, visible_input

SKIP = ('LSE_IndiaTanzania', 'PURSUE_', 'TUEG', 'PD_Rest')                  # datasets left out of the style windows (as in the card)


def load_decoder(path, device):
    """-> (decoder, its checkpoint dict, its backbone, the backbone's config, raw style mode?)."""
    from IO.config import load_config
    from model.Split.diffusion import DiffusionDecoder
    from panels.core.context import load_model
    ck = torch.load(path, map_location='cpu'); d = ck['dims']
    cfg = load_config(ck['args']['config']); M = load_model(cfg, ck['args']['backbone'], device).eval()
    dec = DiffusionDecoder(d['patch_len'], d['patch_stride'], d_z=d['d_z'], d_s=d.get('d_s', M.style_enc.out.out_features), D=d['D'], depth=d.get('depth', 4),
                           heads=d.get('heads', 4), style_mode=d.get('style_mode', 'learned'), z_cross=d.get('z_cross', False)).to(device)
    dec.load_state_dict(ck['decoder']); dec.eval()
    return dec, ck, M, cfg, d.get('style_mode', 'learned') == 'raw'


class Windows:
    """Held-out pretrain windows (eval_windows) with the decoder's conditioning and sampling."""
    def __init__(self, dec, M, cfg, raw, device, n):
        from panels.shared.eval_windows import eval_windows
        self.dec, self.M, self.raw, self.dev = dec, M, raw, device
        self.ds, idx = eval_windows(cfg, n + 300); self.b = self.ds.base_dataset; self.PL, self.PS = self.ds.patch_len, self.ds.patch_stride
        self.ids = [w for w in idx if not self.b.dataset_names[w].startswith(SKIP)]
        self.items = {}

    def item(self, w):
        if w not in self.items:
            ds, b = self.ds, self.b
            it = ds[w]; valid = torch.as_tensor(it[5]).bool(); a, e = int(b.row_valid_start[w]), int(b.row_valid_end[w])
            self.items[w] = dict(w=w, x_un=visible_input(b.data[w], None, b.all_vis[b.trial_to_coords_idx[w]], self.PL, self.PS, (a, e)),
                                 coords=torch.as_tensor(it[1]).float(), t=torch.as_tensor(it[3]).long(), valid=valid, style=it[4]['style'].float(),
                                 corr=it[4]['style_corr'].float(), win=b.target[w].float(), span=(a, e), rec=b.trial_to_coords_idx[w], ds=b.dataset_names[w])
        return self.items[w]

    def cond(self, I, x, mask, style=None, corr=None):
        dev, v = self.dev, I['valid']; xs = x[v][None].to(dev); co = I['coords'][v][None].to(dev)
        with torch.no_grad():
            z, _ = self.M.stage_features(xs, co, time_idx=I['t'][None].to(dev), bool_masked_pos=None if mask is None else mask[v][None].to(dev), valid_channels=None)
            st = (I['style'] if style is None else style)[v][None].to(dev); cr = (I['corr'] if corr is None else corr)[v][:, v][None].to(dev)
            if self.raw:                                                     # raw: the correlation rides in the s_glob slot (the raw decoder ignores s_glob)
                return z.float(), st.float(), cr.float(), co
            s_ch, s_glob = self.M.style_enc(st, cr, co, torch.ones(1, int(v.sum()), dtype=torch.bool, device=dev))
        return z.float(), s_ch.float(), s_glob.float(), co

    def gen(self, I, z, s_ch, s_glob, co, n=1, w=1.0, seed=0):
        from model.Split.diffusion import sample
        dev, v = self.dev, I['valid']; T = I['win'].shape[-1]; a, e = I['span']
        real = torch.zeros(n, int(v.sum()), T, dtype=torch.bool, device=dev); real[:, :, a:e] = True
        rep = lambda u: u.expand(n, *u.shape[1:])
        g = torch.Generator(device=dev).manual_seed(seed)
        return sample(self.dec, rep(z), rep(s_ch), rep(s_glob), rep(co), torch.ones(n, int(v.sum()), dtype=torch.bool, device=dev), real, w=w, gen=g,
                      corr=rep(s_glob) if self.raw else None).cpu()      # [n, Cv, T]

    def donors(self, ws):
        """-> [(content, donor, second donor window or None)]: donor = another recording, same dataset and channel set."""
        out = []
        for w in ws:
            I = self.item(w)
            cand = [u for u in ws if u != w and self.item(u)['ds'] == I['ds'] and self.item(u)['rec'] != I['rec'] and torch.equal(self.item(u)['valid'], I['valid'])]
            if cand:
                u = cand[w % len(cand)]; sec = [q for q in ws if q != u and self.item(q)['rec'] == self.item(u)['rec']]
                out.append((w, u, sec[0] if sec else None))
        return out


def win_style(x, span):
    """[Cv, T] -> the window's style vector: IO/dataset.py style_features of its covariance and 8-band cross-spectra, plus its correlation."""
    a, e = span; x = x[:, a:e].double().numpy(); x = x - x.mean(1, keepdims=True); Cm = x @ x.T / x.shape[1]
    X = np.fft.rfft(x * np.hanning(x.shape[1]), axis=-1); f = np.fft.rfftfreq(x.shape[1], 1 / 200)
    S = np.stack([(X[:, (f >= lo) & (f < hi)] @ X[:, (f >= lo) & (f < hi)].conj().T).real for lo, hi in zip(SPEC_EDGES[:-1], SPEC_EDGES[1:])])
    feat, corr = style_features(Cm, S, np.ones(len(x), bool)); iu = np.triu_indices(len(x), 1)
    return np.concatenate([feat.ravel(), corr[iu]])


def time_style(x, span):
    """[Cv, T] -> per-channel Hjorth mobility and complexity, kurtosis, skewness of the first difference (a reader the style network never sees)."""
    from scipy.stats import kurtosis, skew
    a, e = span; x = x[:, a:e].double().numpy(); d1 = np.diff(x, axis=1); d2 = np.diff(d1, axis=1)
    v0, v1, v2 = x.var(1) + 1e-12, d1.var(1) + 1e-12, d2.var(1) + 1e-12
    mob = np.sqrt(v1 / v0); comp = np.sqrt(v2 / v1) / mob
    return np.concatenate([mob, comp, kurtosis(x, axis=1), skew(d1, axis=1)])
