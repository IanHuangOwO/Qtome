"""One epoch of masked pretraining and one of validation, for any plugin model (its trainer supplies the loss)."""
import logging

import torch
from tqdm import tqdm

from IO.wrappers import MontageBatchSampler
from model.base_trainer import nonfinite_step_report


def unpack_batch(batch, device):
    x_patches, coords, mask, time_indices, _, valid_channels = batch
    x              = x_patches.to(device)      # [B, C, N, L]
    coords         = coords.to(device)         # [B, C, 3]
    time_idx       = time_indices.to(device)   # [B, N]
    valid_channels = valid_channels.to(device) # [B, C]
    B, C, N, L = x.shape
    # (C, N) order is implicit — mask itself carries no axis labels. Must match x_patches'
    # (C, N, L) layout in IO/dataset.py; any consumer reshaping (N, C) instead silently
    # misaligns masked/unmasked patches with no shape error.
    bool_masked_pos = mask.view(B, C, N).to(device)  # [B, C*N] -> [B, C, N]
    # Batches hold one montage (MontageBatchSampler): drop the canonical channels no window
    # in the batch has -- the model is channel-count agnostic, and they are pure padding.
    keep = valid_channels.any(0)
    if not keep.all():
        x, coords, bool_masked_pos, valid_channels = x[:, keep], coords[:, keep], bool_masked_pos[:, keep], valid_channels[:, keep]
    return x, coords, time_idx, bool_masked_pos, valid_channels


def _model_inputs(batch, device, model):
    """Extra model inputs from the batch dict (trial_easpec2raw: the recording's style, card 2026-12-10-style-encoder-v2), the same channels
    dropped as unpack_batch (both axes of the correlation), for a model that declares accepts_style; {} otherwise, so Choir is called as before."""
    if not getattr(model, 'accepts_style', False) or not isinstance(batch[4], dict):
        return {}
    keep = batch[5].any(0)
    if 'xs_logp' in batch[4]:              # v15 (card 2026-12-15-split-v15-predicted-norm): the recording's cross-spectrum inputs
        y = batch[4]
        out = {'xs_logp': y['xs_logp'][:, keep].to(device), 'xs_coh': y['xs_coh'][:, :, keep][:, :, :, keep].to(device), 'xs_keep': y['xs_keep'][:, keep].to(device)}
        if 'xs_S' in y:                    # option 1b (card 2026-12-16-split-content-style-rethink): the cross-spectrum for the alignment module
            out['xs_S'] = y['xs_S'][:, :, keep][:, :, :, keep].to(device)
        if 'xs_in_S' in y:                 # v17 (card 2026-12-22-split-v17-style-swap-training): the swapped input's cross-spectrum, for the removal step
            out['xs_in_S'] = y['xs_in_S'][:, :, keep][:, :, :, keep].to(device)
        if 'xs_rec' in y:                  # v26: which recording a window is from, for the hidden AdaSN
            out['xs_rec'] = torch.as_tensor(y['xs_rec']).to(device)
        if 'x_in2' in y:                   # v17 validation, v18 training too: the same window in another donor's style
            out['x_in2'], out['xs_in2_S'] = y['x_in2'][:, keep].to(device), y['xs_in2_S'][:, :, keep][:, :, :, keep].to(device)
        for k in ('xs_D', 'xs_in_D', 'xs_in2_D'):   # v21b (card 2026-12-24-split-v21-1hz-rotation): burst covariances for the rotation
            if k in y:
                out[k] = y[k][:, :, keep][:, :, :, keep].to(device); out['slots'] = keep.nonzero().flatten().to(device)
        if 'x2' in y:                      # option 1 (card 2026-12-16-split-style-perturbation): the perturbed view and its style inputs
            out['x2'] = y['x2'][:, keep].to(device)
            if 'xs2_S' in y:               # option 1b: the second view's cross-spectrum
                out['xs2_S'] = y['xs2_S'][:, :, keep][:, :, :, keep].to(device)
            if 'xs2_logp' in y:            # option 1; D2 (pair_same) decodes both views with the original s
                out.update(xs2_logp=y['xs2_logp'][:, keep].to(device), xs2_coh=y['xs2_coh'][:, :, keep][:, :, :, keep].to(device))
        return out
    if 'refs' in batch[4]:                 # S-raw (card 2026-12-15-split-raw-soft-in): reference windows [B, n_ref, C, N, L] for the style encoder
        y = batch[4]
        return {'refs': y['refs'][:, :, keep].to(device), 'ref_valid': y['ref_valid'].to(device), 'ref_keep': y['ref_keep'][:, keep].to(device)}
    if 'style' not in batch[4]:
        return {}
    return {'style': batch[4]['style'][:, keep].to(device), 'style_corr': batch[4]['style_corr'][:, keep][:, :, keep].to(device)}


def model_inputs(batch, device, model):
    """_model_inputs, plus for a distilled student (card 2026-12-22-split-v10-distill) the raw target as its own input x_raw."""
    out = _model_inputs(batch, device, model)
    if getattr(model, 'distill_teacher', None):
        if not (isinstance(batch[4], dict) and 'target' in batch[4]):
            raise ValueError('distill_teacher: the dataset gives no separate raw target (normalization trial_viscmn2raw does)')
        out['x_raw'] = recon_target(batch, None, device)
    return out


def recon_target(batch, x, device):
    """What the loss reconstructs: the input x, or the dataset's separate target (normalization trial_ea2raw / trial_raw2rc, IO/wrappers.py), the same channels dropped as unpack_batch."""
    if not isinstance(batch[4], dict):
        return x
    return batch[4]['target'][:, batch[5].any(0)].to(device)


def _ratio_terms(metrics):
    """'<name>_num' / '<name>_den' pairs (epoch means of per-batch sums) -> '<name>' = their ratio, the ratio over
    the whole epoch rather than a mean of per-batch ratios (Choir's per-band recon error)."""
    for k in [k for k in metrics if k.endswith('_num') and k[:-4] + '_den' in metrics]:
        num, den = metrics.pop(k), metrics.pop(k[:-4] + '_den')
        metrics[k[:-4]] = num / den if den > 0 else float('nan')
    return metrics


def train_one_epoch(model, trainer, data_loader, optimizer, scaler, device, epoch, masked, accum=1,
                     **loss_hparams):
    """accum (training_params.pretrain.grad_accum_steps): gradients of `accum` batches summed into one optimizer step (loss / accum);
    1 = one step per batch, as before. The MoE router bias still moves after every forward (per batch)."""
    model.train()
    pbar = tqdm(data_loader, total=len(data_loader), desc=f"Epoch {epoch}",
                bar_format='{desc}: {percentage:3.0f}%|{n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]')

    totals = {"loss": 0.0, "masked": 0.0, "unmasked": 0.0}
    skipped = 0

    for batch_idx, batch in enumerate(pbar):
        x, coords, time_idx, bool_masked_pos, valid_channels = unpack_batch(batch, device)
        # Tokenizer phase: the dataset still generates masks, they're just not used. Must be
        # None, not all-False — get_loss's None branch is the tokenizer phase's full reconstruction.
        if not masked:
            bool_masked_pos = None
        if batch_idx % accum == 0:
            optimizer.zero_grad()
        if hasattr(model, 'set_progress'):   # v15: the predicted normalisation's ramp, per step
            model.set_progress(epoch - 1 + batch_idx / len(data_loader))

        with torch.amp.autocast(device_type='cuda'):
            out = model(x, coords, time_idx, bool_masked_pos=bool_masked_pos, valid_channels=valid_channels, **model_inputs(batch, device, model))
            l_total, l_masked, l_unmasked = trainer.compute_loss(model, recon_target(batch, x, device), out, bool_masked_pos, **loss_hparams)
        # A non-finite loss must never reach backward (see nonfinite_step_report):
        # backwarding a non-finite loss can leave NaN parameters, which nothing recovers
        # from. update_diagnostics is skipped too — it folds `out` into EMA buffers.
        report = nonfinite_step_report(l_total, model, out)
        if report is not None:
            skipped += 1
            if skipped <= 3:
                logging.warning(f"epoch {epoch} batch {batch_idx} skipped: {report}")
            optimizer.zero_grad(set_to_none=True)
            continue

        trainer.update_diagnostics(model, out)

        scaler.scale(l_total / accum).backward()
        if (batch_idx + 1) % accum == 0 or batch_idx + 1 == len(data_loader):
            scaler.unscale_(optimizer)
            own = [p for g in optimizer.param_groups if g.get('own_clip') for p in g['params']]; ids = {id(p) for p in own}      # training_params.pretrain.slow_lr
            grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if id(p) not in ids], max_norm=1.0)  # total norm before clipping
            if own:
                totals["grad_norm_style"] = totals.get("grad_norm_style", 0.0) + float(torch.nn.utils.clip_grad_norm_(own, max_norm=1.0)) * accum
            scaler.step(optimizer)
            scaler.update()
            totals["grad_norm"] = totals.get("grad_norm", 0.0) + float(grad_norm) * accum   # epoch mean over batches = mean over steps

        totals["loss"]     += l_total.item()
        totals["masked"]   += float(l_masked) if not hasattr(l_masked, 'item') else l_masked.item()
        totals["unmasked"] += l_unmasked.item()
        if hasattr(out, 'lb_loss'):
            totals["lb_loss"] = totals.get("lb_loss", 0.0) + (out.lb_loss.item() if hasattr(out.lb_loss, 'item') else float(out.lb_loss))
        for name, v in (getattr(model, '_last_loss_terms', None) or {}).items():
            key = f'mse_{name}'
            totals[key] = totals.get(key, 0.0) + v

        if batch_idx % 5 == 0:
            n = batch_idx + 1
            pbar.set_postfix({
                'L':   f"{totals['loss']     / n:.4f}",
                'msk': f"{totals['masked']   / n:.4f}",
                'vis': f"{totals['unmasked'] / n:.4f}",
            })

    n = max(batch_idx + 1 - skipped, 1)
    epoch_metrics = _ratio_terms({k: v / n for k, v in totals.items()})
    epoch_metrics.update(trainer.epoch_metrics(model, out))
    if skipped:
        logging.warning(f"epoch {epoch}: skipped {skipped}/{batch_idx + 1} non-finite batches")
        epoch_metrics['skipped_batches'] = skipped

    return epoch_metrics


def validate_one_epoch(model, trainer, data_loader, device, masked, **loss_hparams):
    model.eval()
    pbar = tqdm(data_loader, total=len(data_loader), desc="Validation",
                bar_format='{desc}: {percentage:3.0f}%|{n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]')

    totals = {"loss": 0.0, "masked": 0.0, "unmasked": 0.0}

    with torch.no_grad():
        for batch_idx, batch in enumerate(pbar):
            x, coords, time_idx, bool_masked_pos, valid_channels = unpack_batch(batch, device)
            if not masked:
                bool_masked_pos = None

            with torch.amp.autocast(device_type='cuda'):
                out = model(x, coords, time_idx, bool_masked_pos=bool_masked_pos, valid_channels=valid_channels, **model_inputs(batch, device, model))
                l_total, l_masked, l_unmasked = trainer.compute_loss(model, recon_target(batch, x, device), out, bool_masked_pos, **loss_hparams)
            trainer.update_diagnostics(model, out)

            totals["loss"]     += l_total.item()
            totals["masked"]   += float(l_masked) if not hasattr(l_masked, 'item') else l_masked.item()
            totals["unmasked"] += l_unmasked.item()
            if hasattr(out, 'lb_loss'):
                totals["lb_loss"] = totals.get("lb_loss", 0.0) + (out.lb_loss.item() if hasattr(out.lb_loss, 'item') else float(out.lb_loss))
            for name, v in (getattr(model, '_last_loss_terms', None) or {}).items():
                key = f'mse_{name}'
                totals[key] = totals.get(key, 0.0) + v

            if batch_idx % 5 == 0:
                n = batch_idx + 1
                pbar.set_postfix({
                    'L':   f"{totals['loss']     / n:.4f}",
                    'msk': f"{totals['masked']   / n:.4f}",
                    'vis': f"{totals['unmasked'] / n:.4f}",
                })

    n = batch_idx + 1
    val_metrics = _ratio_terms({k: v / n for k, v in totals.items()})
    val_metrics.update(trainer.epoch_metrics(model, out))

    return val_metrics
