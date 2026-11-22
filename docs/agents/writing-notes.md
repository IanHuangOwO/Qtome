---
type: guide
tags: [guide]
---
# Writing notes

The vault is `docs/` (Obsidian). Every note is one markdown file in `docs/notes/<kind>/` (`cards`, `reports`, `decisions`, `paper`, `methods` = how each figure folder's numbers are made; the index notes `reports-index`, `references-overview` and `analysis-overview` sit in `docs/notes/` itself), with frontmatter and `[[wikilinks]]`. Links use the file name only, so a note can move between folders.
Tables, scripts and raw numbers a note cites go in `docs/files/<note name>/`. Figures drawn by the panels land in `docs/figures/`
(`runs/<recipe>_analysis/s<k>/` for one seed run's panels, the rest at `docs/figures/<backbone-group>/`); embed them with a relative link, `![](../figures/...)`.
`docs/` is mostly git-ignored (see `.gitignore`); only `agents/` stays tracked.

## Frontmatter

```
---
type: card | report | decision | reference | guide | note
status: open | adopted | rejected | closed | finding | superseded | final | archived | review
date: YYYY-MM-DD
tags: [pretrain, masking, loss, architecture, qlets, head, finetune, noise-removal, data, evaluation, paper]
related: ["[[other-note]]"]
---
```

`status` for a card is its verdict: adopted, rejected, closed (stopped without a result), finding (a measurement, nothing to adopt), open (not run yet).
`review` marks a note whose status nobody has judged. `related` lists the notes it points at in the body (the card and its report always point at each other).

## Which kind of note

- **card** (`YYYY-MM-DD-<topic>`): one planned piece of work, written before it is done: a pre-registered experiment (question, change, criteria, then the result) or a plan for a code change (why, steps, how to check, questions). `status: open` while it is not done; there is no separate plan note, and an outdated open card is deleted.
- **report** (`YYYY-MM-DD-<topic>-report`): a comparison or pipeline run that may touch several cards; its folder is `docs/files/<same name without -report>/`.
- **decision** (`NNNN-<topic>`): rare. Only for a hard-to-reverse choice with a trade-off. Experiment verdicts stay in cards. No new one was needed since 2026-10-07.
- **reference** (`paper/`): one note per paper (`<arXiv id>_<Name>`), PDFs stay in `docs/references/`; rebuttal arguments are `paper/rebuttal-notes`.
- Rules for anyone reporting numbers are guides in `docs/agents/` (tracked), for example `finetune-evaluation`; a measured finding is a report.

Start from `docs/_templates/`, save the note in the folder of its type (Obsidian's Templates plugin reads that folder). After adding or closing a note run
`python -m tools.misc.doc_index` to rebuild `docs/Home.md`. In text, name another note as `[[note]]` or `[[note|label]]`; name a
file as a plain path. Outside `docs/` (code comments, CLAUDE.md) write the path, `docs/notes/<note>.md`.

## Figures that were deleted

`docs/figures/` is regenerable and not backed up. Removed on 2026-10-29 to save about 230 MB: the per-epoch reconstruction snapshots
(`figures/runs/<recipe>_analysis/s<k>/pretrain/recon/`, redraw with `python analyze.py pretrain --run <backbone> --panel snapshot`) and the per-fold finetune
training dashboards (`*fold*_training_dashboard.png`, redraw with `--panel training_dashboard` on the finetune stage). A report that needs a figure
to outlive its run copies it into `docs/files/<report>/`.

## Vault backup

`docs/` is its own git repository (separate from the main repo, which tracks only `docs/agents/`). It tracks the notes, templates, scripts and small
tables; `figures/`, PDFs, `*.pt`, `*.npz` and `agents/` are ignored. Commit it at each topic change with the report; push only to a remote the user names. There is no remote: the off-disk copy is a `git bundle` on the Expansion drive (`/run/media/mamechin/Expansion/iansaididontcare/CNElab/cnelab_model_trainer/qtome/docs_vault_<date>.bundle`, newest 2026-11-22; restore with `git clone <bundle> docs`), first written 2026-10-30 when the pre-restructure copy `docs_backup_2026-10-28` was deleted. Write a fresh bundle after big changes (`git bundle create <path> --all`, then `git bundle verify`).

## The paper as markdown

The paper is LaTeX (`docs/paper/main.tex`, `sections/*.tex`). `docs/paper/paper.md` is a generated copy for the vault and for agents: run
`python docs/paper/make_md.py` after editing the .tex (needs `pandoc` on PATH, or `PANDOC=/path/to/pandoc`; `pip install pypandoc_binary` brings one).
Never edit `paper.md` by hand. Citations stay `[@key]`, equations `$...$`, figures link to `docs/paper/figures/`.
