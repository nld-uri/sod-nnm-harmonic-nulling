# Harmonic nulling of nonlinear normal modes by smooth orthogonal decomposition: code and stored results

Code, stored outputs and figure data for the article *Harmonic nulling of nonlinear normal modes by smooth orthogonal decomposition* by David Chelidze (Nonlinear Dynamics Laboratory, University of Rhode Island), prepared for *Nonlinear Dynamics*. (Companion theory paper with Jason Smith: *Why damping biases smooth orthogonal decomposition: circulation, forcing mismatch, finite windows, and noise*, submitted to the *Journal of Sound and Vibration*.)

Archive: Zenodo, https://doi.org/10.5281/zenodo.24573788 (DOI reserved; the record is published from this repository's contents at submission).
License: MIT (`LICENSE`). Citation: `CITATION.cff`.

Every number, table and figure of the article is produced from the models by the scripts in `python/`. There are no measured data.

## Environment

Python 3.12 with NumPy 2.5, SciPy 1.18, mpmath 1.4 and Matplotlib 3.10.9 (`requirements.txt`). Figures use real LaTeX text (`text.usetex`), so a TeX installation with `latex` and `dvipng` must be on `PATH`. Matplotlib 3.10.9 is required to reproduce the figure PDFs exactly; newer versions change the tick labels of log axes.

## Running

Run each script from inside `python/` with that folder on `PYTHONPATH`:

```
cd python
PYTHONPATH=. python t25_mp_bound.py      # writes stdout; compare with out_t25_all.txt
PYTHONPATH=. python mkfig_bound.py       # writes ../figures/fig_bound.pdf
```

Each `out_*.txt` file is the stored standard output of the script of the same stem. Exceptions: `t28_baselines.py`, `t42_nnm2_contamination.py`, and `t43_3dof_double_noise.py` write `out_t28.txt`, `out_t42.txt`, and `out_t43.txt` themselves. Scripts that use random noise state their NumPy seed in the code. `t25_mp_bound.py` (60-digit harmonic balance) takes about 16 minutes; the other scripts take seconds to a few minutes.

## Results and the scripts that produce them

Section, figure and table numbers refer to the revised manuscript (Appendix B, Table B1). Scripts and stored outputs are in `python/`.

| result in the article | script(s) | stored output |
|---|---|---|
| 2-DOF frequency errors and harmonic ratios (Sect. 5.1) | `nl2.py`, `t40_nnm_text_numbers.py` | `out_nl2.txt`, `out_t40.txt` |
| Fig. 1 (harmonic nulling at $H = 71$) | `mkfig_harmonic.py` | `figures/fig_harmonic.pdf` |
| 60-digit bound, Table 2, Fig. 2 | `t25_mp_bound.py`, `mkfig_bound.py` | `out_t25_all.txt`, `out_t25_ir.txt`, `run25_all.pkl`, `figures/fig_bound.pdf` |
| linear frequency $\omega_4$ of the 4-DOF chain | `t40_nnm_text_numbers.py` | `out_t40.txt` |
| normal-form backbone check | `t11_ssm_check.py` (with `ssm_param.py`) | `out_t11.txt` |
| manifold check, Fig. 3 | `t13_manifold.py`, `mkfig_manifold.py` | `out_t13.txt`, `figdata_manifold.npz`, `figures/fig_manifold.pdf` |
| SSM decay statistics, Fig. 4(a,b) | `t14_ssm_damped.py`, `t14_numbers.py` | `out_t14.txt`, `out_t14_numbers.txt`, `run14_ssm.pkl` |
| covector rotation fit and its convergence, Fig. 4(c) | `t15_ssm_rotation.py`, `t15b_convergence.py`, `mkfig_ssm.py` | `out_t15.txt`, `out_t15b.txt`, `figdata_ssm_rot.npy`, `figdata_t15b.npz`, `figures/fig_ssm.pdf` |
| closure, phase locking, compensation | `t17a_closure.py`, `t17b_phase_comp.py`, `t17c_envelope.py`, `t17d_random_phase.py` | `out_t17.txt`, `out_t17b.txt`, `out_t17d.txt` |
| freezing, decay noise and lags | `t18_harmonic_comp.py`, `t26_freeze_chirp.py`, `t27_decay_lag_closed.py` | `out_t18.txt`, `out_t18_b0.001.txt`, `out_t26.txt`, `out_t27.txt` |
| lagged quotient, noise on closed orbits, Fig. 5 | `t24_lagged_quotient.py`, `t23_closed_nulling.py`, `mkfig_nullnoise.py` | `out_t24.txt`, `out_t23.txt`, `figdata_nullnoise_closed.npz`, `figures/fig_nullnoise.pdf` |
| backbone comparison (2-DOF and 3-DOF), Fig. 6 | `t28_baselines.py`, `t28b_ssm_range.py`, `nl8.py`, `mkfig_fep.py` | `out_t28.txt`, `out_t28b.txt`, `run28_baselines.pkl`, `run28_second.pkl`, `bb.pkl`, `figures/fig_fep.pdf` |
| NNM2 contamination, 3-DOF observability, $A_{\mathrm{rms}}$ backbone, Fig. 7 | `t42_nnm2_contamination.py`, `t43_3dof_double_noise.py`, `t28_baselines.py`, `mkfig_limits.py` | `out_t42.txt`, `t42.npz`, `out_t43.txt`, `t43.npz`, `figures/fig_limits.pdf` |
| ratios combining stored outputs | `t41_nnm_derived_ratios.py` | `out_t41.txt` |
| graphical abstract | `mkfig_graphical_abstract.py` | `figures/graphical_abstract.*`, `figures/graphical_abstract_numbers.json` |

Shared modules: `nl.py`, `nl4.py` (models, shooting, harmonic balance), `ssm_param.py` (normal-form parametrization of the invariant manifold), `plotprefs.py`, `nld_figstyle.py`, and `nld_figlayout.py` (vendored NLD house figure styling).

Figure numbers refer to the revised manuscript; the graphical abstract is unnumbered.
