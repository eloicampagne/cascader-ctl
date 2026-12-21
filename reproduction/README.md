# Reproducing the CTL results

Run the following commands from the repository root with Python 3.10 or later.
Install the project once with `python -m pip install -e .`. Replaying the
archived scores requires neither training data nor pretrained weights.

## Main results and ablations

```bash
P=reproduction/scripts/probabilistic
python "$P/main_tables_full.py"
python "$P/export_ladder.py"
python "$P/alloc_uniform_trees.py" --report
python "$P/oracle_distance.py" --report
python "$P/closedform_compare.py"
python reproduction/scripts/shared_init/shared_init_report.py
python reproduction/scripts/tworegime_2opt_compare.py
```

| Question | Where to check the result |
|---|---|
| Q1. Intermediate transfer | See the boundary experiments below. The main archives cover Q2–Q4. |
| Q2. Chain versus branching | `main_tables_full.py` counts wins among cascades. `tworegime_2opt_compare.py` compares the synthetic runs by scatter and budget. |
| Q3. Individual, Star and Reptile | `main_tables_full.py` writes LaTeX rows to `scripts/probabilistic/results/tables/` and prints the counts. The separate `shared_init_report.py` writes forward-only costs to `scripts/shared_init/shared_init_summary.csv`. |
| Q4. Design choices | `export_ladder.py` regenerates `ladder_seeds.csv` and `ladder_summary.csv` in `scripts/probabilistic/results/paper/`. Compare them with [the archived CSVs](results/ablations/). The two report commands test allocation and task distance. |

The two ZIP files in [results/main](results/main/) contain one CSV per
dataset, model and seed, including the additional Reptile interpolation
rates. Each `eta` field encodes the learning rate, Reptile interpolation
coefficient (zero for other methods), smoothing weight C and shrinkage
weight nu, separated by pipes. Seeds 500–504 select configurations. Seeds
0–19 estimate performance. Classification errors become accuracy percentages
in the tables. The daggers use one-sided paired t-tests with Holm correction
over four cascades. The ablation counts use paired one-sided Wilcoxon tests
at the 1% level.

The [baselines](results/baselines/) include closed-form references and
the 33 forward-only settings with complete pooled training runs. The
[scaling results](results/scaling/) include measured wall times, critical
paths and the ResNet-18 block experiment. Wall times depend on the machine.

## Training from scratch

Set `CASCADER_DATA_DIR` as described in the [data guide](../README.md#data).
Set `LTSF_DATA_DIR` to the directory containing `electricity.csv` and
`solar_AL.txt`. The full WEAVE-UK panel and CelebA features are external.
Use `final_table.py` followed by `reptile_eps.py` for the main grids.
The analysis scripts prefer local CSVs for each grid under
`scripts/probabilistic/results/` and reject incomplete file counts.
For a small independent run, use a separate output directory.

```bash
CTL_FINAL_OUT=smoke python reproduction/scripts/probabilistic/final_table.py --datasets Syn --models linear --seeds 500 --workers 1
```

## Historical experiment drivers

The scripts under `scripts/` run from the checkout. The synthetic chain
comparison uses the packaged implementation through `scripts/compat/`
when the original sibling `CTL/` directory is absent. Set `CTL_SYN=subspace`
and `CTL_ALLOC=floor1` when retraining the paper's synthetic grid.
Other historical drivers may still require that sibling directory,
its data files or additional libraries. The table replay above is independent
of that layout.

## What corresponds to what

| script | packaged equivalent |
|---|---|
| `table1_nonconvex.py` | `cascader.methods`, `cascader.data` |
| `table2_permethod_lowbudget.py` | `cascader main-table --eta-mode per-method` |
| `star_alloc_test.py`, `star_root_fraction.py`, `cascade_root_fraction.py` | `cascader root-fraction` |
| `depth_sweep.py`, `root_depthcentral.py` | `cascader rooting` |
| `scatter_sweep.py` | `cascader tworegime` |
| `online_arrival.py` | `cascader online` |
| `scale_tasks.py`, `large_t_chain_vs_mst.py` | `cascader scaling` |
| `weave_tune_on_validation.py` | `cascader.data.weave_collection(val_size=...)` |
| `exact_root.py` | `cascader.methods`, root initialized at its least-squares solution |
| `stronger_baselines.py` | `cascader.methods`, Star with an exact root or momentum, Individual with momentum, water-filling allocation |
| `syn/syn_suite.py`, `syn/main_ext.py`, `syn/main_exact.py` | `cascader main-table` on `load("Syn")` |
| `syn/mst_depth.py` | `cascader.trees`, depth of CTL-MST up to $T=10000$ |
| `repro_main.py` | main tables (linear and MLP) with the current package, WEAVE-UK rate selected on its validation slice |
| `randchain.py`, `randtree_sle.py` | random chain and RandTree under SLE against Chain and CTL-MST |
| `contraction.py` | empirical contraction rates of the refinements, linear and MLP |
| `proxy_true_distance.py` | gradient proxy against the distances between task optima on Synth |
| `fig_tworegime.py` | tree-chain figure, from `scripts/tworegime_final_raw.csv` |
| `fig_boundary_setup.py`, `boundary_phase_fig.py` | geometry and boundary of the condition of Theorem 2.5 on noiseless quadratics |
| `fig_landscapes.py` | schematic of local contraction with unique and multiple minimizers |
| `syn/fig_syn_tasks.py` | task optima of the Synth generator |
| `../tworegime_pilot/` | tree-chain grid under variants of the generator ($n=512$, $\sigma=0.5$) |

The rest have no packaged equivalent. They cover the pretrained-feature and
foundation-model studies, the M5 hierarchy, structural heterogeneity, the
parallelism measurements, the alternative distance audits and several
exploratory studies.

## Scripts added for the current version

Synthetic dataset. The scripts here generate Syn-10 by default; set
`CTL_SYN=subspace` to use Syn, the subspace generator of the paper ($d=40$, $r=3$).
`syn/` holds the Syn suite, which imports the package from `../../src`:
`syn_suite.py` runs the main tables, the closed forms, the pooled model, the
tree--chain grid and the mechanism data, `syn_report.py` summarizes them and
`emit_syn_rows.py` writes the table rows into the paper source given by `PAPER_TEX`.

| script | appendix |
|---|---|
| `boundary_phase.py`, `boundary_phase_fig.py` | measured boundary of the CTL-vs-direct condition |
| `syn/precond_control.py`, `syn/precond_report.py`, `syn/emit_precond_tables.py` | preconditioned refinements and task conditioning |
| `mechanism_individual.py`, `mechanism_edge_vs_depth_2opt.py`, `mechanism_logratio.py` | parent distance against depth |
| `fig_depth_diagnostics.py`, `mlp_depth_syn.py`, `mlp_depth_syn_ind.py`, `mlp_depth_2opt.py` | depth diagnostics |
| `tworegime_configs.py`, `tworegime_final.py`, `tworegime_zahn_local.py`, `zahn_local.py` | tree--chain grid, local and global cut criteria |
| `proxy_ablation_floor1.py`, `emit_proxy_ablation_table.py` | distance proxies |
| `fig_robustness_sweep.py`, `fig_robustness_plot.py` | robustness to the generator |
| `root_tally.py` | sensitivity to root selection |
| `twoopt.py` | 2-opt exchanges imported by `table1_nonconvex.py` |
| `eta_ext.py` | learning-rate grid extended above $0.5$ for every method (Appendix B), merged with the raw CSVs of `repro_main.py`; writes `eta_ext/` |
| `step_condition.py` | share of tasks whose selected rate satisfies $\eta<2/L$ (Appendix B), from the summaries of `repro_main.py` and `eta_ext.py` |
| `shared_init/pooled_ft.py`, `shared_init/reptile_ext.py`, `shared_init/reptile_eps_ext.py` | shared initializations (pooled model, Reptile) against the cascades at equal cost, Synth, WEAVE-UK and the image datasets (Appendix F.2, Reptile column of the main tables) |
| `shared_init/pooled_ft_ltsf.py`, `ltsf_tasks.py` | the same on Electricity and Solar-AL; `ltsf_tasks.py` reads `electricity.csv` and `solar_AL.txt` from `LTSF_DATA_DIR` (default `~/Downloads`) |
| `shared_init/shared_init_report.py` | Table of Appendix F.2 and the Reptile column, from `shared_init/results*/` |

`shared_init/pooled_ft.py` writes one CSV per (dataset, model, seed) to
`shared_init/results/`; `reptile_ext.py` adds MLP rates $0.7$ to $4$ in
`results_ext/`, and `reptile_eps_ext.py` adds $\varepsilon=0.03$ on Synth and the
image datasets in `results_eps/`. Run them in that order, then
`shared_init_report.py`. `eta_ext.py` and `step_condition.py` expect the raw CSVs
and summaries of `repro_main.py` next to them.

Figures go to `FIG_DIR` (default `figures/`). `syn/precond_control.py` reads the
image datasets from `CASCADER_DATA_DIR`.

## Robustness checks

Three checks outside the manuscript, under the protocol of the main tables. The raw
grids are in `results/review/*.zip`, and the reports read them when the result
folders are absent.

| script | check |
|---|---|
| `probabilistic/valpool_tune.py`, `probabilistic/valpool_reptile_eps.py`, `probabilistic/valpool_report.py` | tuning seeds of FMNIST, CIFAR-10 and CelebA scored on a pool held out of the training split, so that no tuning image is an evaluation image; the report compares the selected configurations and the cells of the main tables (`results/review/valpool_report.csv`) |
| `probabilistic/indiv_shared.py`, `probabilistic/indiv_shared_report.py` | Individual from one common initialization, then the backward pass on the Chain-2opt tree (`results/review/indiv_shared_report.csv`) |
| `proxy_unnorm.py`, `proxy_unnorm/report.py` | unnormalized gradient distance $\lVert X_u^\top y_u-X_v^\top y_v\rVert$ in the distance ablation of `proxy_ablation_floor1.py`; raw CSVs in `proxy_unnorm/` |

## One caveat

These scripts read `CTL_ALLOC` for the allocation regime; the package reads
`CASCADER_ALLOC`. Both default to `floor1`, which is the regime the reported
tables use. Output written before the allocation fix used a version of
`_alloc_from_weights` that clamped shares to one after apportioning and therefore
overspent the budget -- any CSV predating that fix is not comparable with the
current ones.
