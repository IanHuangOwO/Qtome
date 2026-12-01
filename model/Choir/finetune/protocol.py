"""Protocol -> split and head: training_params.finetune.protocol picks the shared split and Choir's head and optimiser for it."""
import json

from IO.config import apply_overrides
from IO.splits import protocol_split


CHOIR_HEADS = 'configs/Choir/protocol_heads.json'


def apply_protocol(config, heads=CHOIR_HEADS):
    """training_params.finetune.protocol = <name>: the protocol's split (IO/splits.py protocol_split: the shared table
    plus per-dataset settings), then Choir's head and optimiser settings for it (configs/Choir/protocol_heads.json,
    dotted keys in order). No protocol key: unchanged."""
    name = config['training_params']['finetune'].get('protocol')
    if not name:
        return config
    split = protocol_split(name, list(config['dataset_params']['finetune']))
    table = {k: v for k, v in json.load(open(heads)).items() if not k.startswith('_')}
    if name not in table:
        raise ValueError(f"protocol {name!r} has no Choir head in {heads}")
    return apply_overrides(config, [f'training_params.finetune.split={json.dumps(split)}'] +
                           [f'{k}={json.dumps(v)}' for k, v in table[name].items()])
