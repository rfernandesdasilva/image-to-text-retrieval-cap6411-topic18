# Final Report (CVPR LaTeX Template)

This folder contains the complete, self-contained **6–8 page CVPR LaTeX** source for CAP 6411 Final Project (Topic 18).

## Files
- `main.tex` — Full conference-style manuscript (Abstract, Introduction, Related Work, Problem Setup & Data, Method, Experiments, Discussion & Limitations, Conclusion, Contribution Statement, GenAI Disclosure).
- `cvpr.sty` — CVPR two-column 10pt Times style sheet (US letter, 6.875 × 8.875 in text area, zero external font dependencies).
- `references.bib` — Complete BibTeX bibliography (18 entries).
- `figures/fig1_pareto.pdf` — Accuracy vs. Galaxy S22 QNN latency Pareto frontier & GFLOPs-vs.-latency scatter.
- `figures/fig2_npu_diagnosis.pdf` — S22 HTP NPU cycle breakdown (QuickGELU vs. erf/tanh GELU) & 100-iteration INT8 w8a8 drift.
- `figures/fig3_compression.pdf` — Single-block depth importance screen & token-reduction+KD vs. depth-pruning+KD comparison.
- `figures/fig4_domain_and_test.pdf` — Training ablations/caption-style bias & held-out test fold results with 95% CIs.

## How to Compile to PDF
### Overleaf (recommended)
1. Zip the `report/` folder (or upload `main.tex`, `cvpr.sty`, `references.bib`, and `figures/*.pdf` into a new Overleaf project).
2. Set **Compiler** to `pdfLaTeX` and **Main document** to `main.tex`.
3. Click **Recompile**.

### Local TeX Live / MiKTeX
```bash
cd report
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Note Before Submitting
- Review the **Contribution Statement** in `main.tex` (near the end) and adjust any per-member wording if desired.
- Regenerate all figures directly from experiment outputs via `.venv/python scripts/build_report_figures.py`.
