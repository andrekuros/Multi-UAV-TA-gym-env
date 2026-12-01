# Paper — IEEE TAES submission (branch `taes-rework`)

*When and Where to Replan: Information, Replanning Policy, and Search Posture in Multi-UAV Allocation of Perishable Tasks*

TAES uses single-blind review: author name and repository URL are in the manuscript.
Regular papers: $200 per printed page beyond 10 (current draft: 8 pages).

## Build
```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Regenerate every number, table and figure
All numbers in the text come from `tables/numbers.tex`; tables from `tables/*.tex`.
Never edit these by hand.
```bash
# 1) experiments (≈1.5 h on 2 cores; CSVs are committed under experiments/results/taes/)
bash experiments/taes/run_all.sh
# 2) tables + numbers, figures
python -m experiments.taes.make_tables
python -m experiments.taes.plot_taes
# 3) harness identities (legacy reproduction, CRN, AWACS, bound >= replay)
python -m pytest tests -q
```

## Figures
- `figures/fig_taes_framework.pdf` — evaluation pipeline
- `figures/fig_taes_pareto.pdf` — on-time vs replans / reassignments
- `figures/fig_taes_sweep.pdf` — sensing radius and cueing delay
- `figures/fig_taes_bound.pdf`, `fig_taes_contrasts.pdf` — supplementary (data also in tables)

## Before submission (TODO)
- Author e-mail, ORCID, affiliation details, acknowledgments (`main.tex` TODO markers).
- Author biography/photo for the final version (TAES style).
- Zenodo DOI for the release tag, cited in `refs.bib` (`multi_uav_ta_gym`).
- Legacy material from the earlier draft (escort/commit suites, ContextPair training) is not part
  of this submission; see git history before commit 12cffad.
