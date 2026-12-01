"""training_dashboard: the finetune training-curve dashboard, drawn from the stored history.json: every fold of every cell of the groups'
backbones under --head (<cell>/finetune/run_<fold>/history.json) -> backbone_figures(<backbone>)/finetune/<head>/<cell>/<fold>_training_dashboard.png (panels/core/context.py)."""
import glob
import os

from IO.config import CHOIR_OUTPUT
from model.history import History
from panels.core.context import backbone_figures
from panels.shared.dashboard import ChoirDashboard

PRESETS = set()


def draw(ctx):
    for bb in ctx.groups.values():
        for path in sorted(glob.glob(f'{CHOIR_OUTPUT}/{bb}/finetune/{ctx.head}/*/finetune/run_*/history.json')):
            parts = path.split(os.sep); cell, fold = parts[-4], parts[-2]
            out = os.path.join(backbone_figures(bb), 'finetune', ctx.head, cell)
            ChoirDashboard(output_dir=out, history=History.load(path)).plot_finetune(filename=f'{fold}_training_dashboard.png')
