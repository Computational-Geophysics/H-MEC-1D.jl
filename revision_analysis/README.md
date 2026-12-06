# Analysis and figure scripts

Python 3 with numpy, scipy, matplotlib (LaTeX text rendering) and cmcrameri.
Set `HMEC_RUNS` to the directory that holds the simulation outputs and `HMEC_FIGS` to the output directory, then run a script from the repository root, e.g.

    HMEC_RUNS=runs HMEC_FIGS=figures_revision python3 revision_analysis/fig_rsf.py

| Script | Output | Runs used |
|---|---|---|
| fig_rsf.py | Fig. 4 | RSF_uni_ny401, _ny801, _ny1001, _ny1601 |
| fig_mesh.py | Fig. 6 | RS_ref, RS_mesh_b100, RS_mesh_b25, RS_ctrl_nodarcyinertia, RS_ctrl_frozenpeff |
| fig_lsa_num.py, lsa_measure.py | Fig. 8 | LSA_num_m0 ... m32 |
| fig_validation.py, perm_test.py | Fig. 10, kappa = 1.32 | RS_ref, RS_k4 |
| fig_slowslip.py | Fig. 11 | RS_ref, RS_k4, SSE_k*, DIL_* |
| param_map.py | Fig. 12 | none (Eq. 33) |
| fig_lsa_theory.py | Fig. 9 | none (Eqs. 25-29) |
| mesh_table.py, mesh_compare.py | Table 2 | RS_ref, RS_mesh_b100, RS_mesh_b25 |
| paper_numbers.py | numbers quoted in the text (Secs. 3.2, 4.3, 4.4, 4.7, 4.8, 5.3, 5.5) | RS_ref, RS_mesh_b25, RS_ctrl_*, RS_nodil, DIL_*, LSA_num_m0 |
| band.py | band metrics h, h50, h90, V used by all scripts | |
| hstyle.py | common figure style | |
| lsa_full.py | dispersion relation with the vertical momentum balance (Appendix A) | none |

The run commands and settings of every simulation are in `RUNS.md`.

Figs. 1, 5 and 7 are composed with `fig1.tex`, `compose.tex` and `c6.tex` (pdflatex), see the main README.
