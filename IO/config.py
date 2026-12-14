"""Config loading, `--set` overrides, run-output paths and the run log, shared by every entrypoint (train_*.py, cache_feature.py, analyze.py).
A run config is one complete JSON file: copy a template and edit it."""
import json
import logging
import os
import re
import sys
from datetime import datetime


_RUN = r'(?=(tiny|small|medium|large|abl|pretrain|smoke|beta|pool|v\d|tokenizer|final))'
_ATOM = re.compile(r'(?<!Q-)\b[A-Za-z0-9_]*[Aa]tom[A-Za-z0-9_]*')


def legacy(x):
    """Names written before the 2026-12-01 rename (Qlet -> Choir, qlet / atom -> tune, run qlet_* -> choir_*) and before the 2026-10-27 one
    (Qtome -> Qlet, qtome_* runs) -> today's, recursively over dict keys and string values (configs, build_config, head_config, state-dict keys,
    stored paths). Kept: anatomy, Q-atom / qatom (history), the conda env / repo name qtome."""
    if isinstance(x, dict):
        return type(x)((legacy(k), legacy(v)) for k, v in x.items())
    if isinstance(x, list):
        return [legacy(v) for v in x]
    if not isinstance(x, str):
        return x
    s = x.replace('output/Qtome/qtome_', 'output/Choir/choir_').replace('Qtome', 'Choir')
    s = re.sub(r'\bQlets\b', 'Tunes', s).replace('QLET', 'CHOIR').replace('Qlet', 'Choir')
    s = re.sub(r'qlet_' + _RUN, 'choir_', s).replace('qlets', 'tunes').replace('qlet', 'tune')

    def tok(m):
        t = m.group(0)
        if t.lower().startswith('anatom') or 'qatom' in t.lower():
            return t
        for a, b in (('Atoms', 'Tunes'), ('Atom', 'Tune'), ('atoms', 'tunes'), ('atom', 'tune')):
            t = t.replace(a, b)
        return t
    return _ATOM.sub(tok, s)


def legacy_names(cfg: dict) -> dict:
    """A config written before the renames, in today's names (see legacy); model_params.Choir -> model_params.Split (2026-12-14: Split is the
    only model, its finetune configs kept Choir's key until then)."""
    cfg = legacy(cfg)
    mp = cfg.get('model_params')
    if isinstance(mp, dict) and 'Choir' in mp and 'Split' not in mp:
        mp['Split'] = mp.pop('Choir')
    return cfg


def legacy_ckpt(ck):
    """A loaded checkpoint (backbone: build_config + model_state_dict; head: head_config + model_state_dict + backbone_checkpoint) in today's
    names: config keys and values, state-dict keys (atoms.* -> tunes.*), stored paths. Tensors untouched."""
    if not isinstance(ck, dict):
        return ck
    out = dict(ck)
    for k in ('build_config', 'head_config', 'backbone_checkpoint'):
        if k in out:
            out[k] = legacy(out[k])
    if isinstance(out.get('model_state_dict'), dict):
        out['model_state_dict'] = type(out['model_state_dict'])((legacy(k), v) for k, v in out['model_state_dict'].items())
    return out


def load_config(path: str) -> dict:
    with open(path, 'r') as f:
        return legacy_names(json.load(f))


def apply_overrides(cfg: dict, sets) -> dict:
    """In place: each 'dotted.key.path=value' in sets. value is parsed as JSON (numbers, true,
    null, lists, objects) and falls back to a plain string; a numeric path segment indexes a
    list (model_params.Split.finetune.features.0.time_rank=1). Missing dict keys are created,
    so a typo adds a key rather than failing -- check the config.json snapshot a run writes."""
    for item in sets or []:
        key, sep, raw = item.partition('=')
        if not sep:
            raise ValueError(f"--set expects key=value, got {item!r}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node, parts = cfg, key.split('.')
        for part in parts[:-1]:
            node = node[int(part)] if isinstance(node, list) else node.setdefault(part, {})
        last = parts[-1]
        if isinstance(node, list):
            node[int(last)] = value
        else:
            node[last] = value
    return cfg


SPLIT_OUTPUT = 'output/Split'   # every Split run (backbones and their finetune heads); tools resolve backbones here


def model_output_root(config: dict, mode: str = 'pretrain') -> str:
    """output/<model_type>: each model's runs live in their own folder (output/Split/, output/EEGNet/, ...)."""
    return os.path.join('output', config['training_params'][mode].get('model_type', 'Split'))


def resolve_output_path(config: dict, mode: str = 'pretrain') -> str:
    """Return this run's path segment under output/ -- training_params.<mode>.output_path
    if set, else '<model_name>/pretrain' for a pretrain run (pretrain artifacts always
    nest under pretrain/, so a backbone's later finetune/ runs never share a level with
    them) or plain model_name for a finetune run. output_path is separate from
    model_name (a clean identity string, e.g. logged in train_pretrain.py) so a path can
    carry a subfolder without model_name itself doing double duty as a path."""
    tp = config['training_params'][mode]
    if 'output_path' in tp:
        return tp['output_path']
    return f"{tp['model_name']}/pretrain" if mode == 'pretrain' else tp['model_name']


def resolve_output_dir(config: dict, *sub_dirs: str, mode: str = 'pretrain') -> str:
    """Return output/<model_type>/{output_path}/{sub_dirs...} and create it."""
    path = os.path.join(model_output_root(config, mode), resolve_output_path(config, mode=mode), *sub_dirs)
    os.makedirs(path, exist_ok=True)
    return path


def setup_logger(output_dir):
    """Log to <output_dir>/train_<timestamp>.log and stdout; returns (logger, timestamp)."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    file_handler = logging.FileHandler(os.path.join(output_dir, f'train_{timestamp}.log'))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger, timestamp
