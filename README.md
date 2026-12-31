# Conformal prediction for UCS and XCS (rule-based learning classifier systems)

Code and result files for a study of split conformal prediction (class-wise thresholds, alpha = 0.1) on the rule systems
UCS (scikit-ExSTraCS) and XCS (scikit-XCS), compared with logistic regression, kNN, SVM, random forest, MLP, gradient boosting,
decision tree, RIPPER and TabPFN v2. Scores: APS, ES-APS (UCS only, c = 0.1), SAPS, RAPS; Mondrian (group-wise) thresholds;
pooled UCS populations; deferral of conflicting cases.

What the study finds, in short: the usual conformal score under-covers the cases a model finds hardest and APS repairs only
part of this; rule systems give longer sets than the best baselines on standard data; they give shorter valid sets on
multiplexer problems (high-order interactions), not on real rule-based datasets; and class-wise thresholds keep rare classes covered.
This is a measurement study, not a new winning method.

## Setup
    python -m venv tv
    tv\Scripts\activate          (Windows)   |   source tv/bin/activate (Linux, Mac)
    pip install -r requirements.txt

Run every script from the `code/` folder (scripts import each other). Datasets are public (UCI, OpenML, scikit-learn) and are
downloaded at the first run into `data_cache/`. Seeds are the repeat numbers 0..N-1. Every script is resumable: it appends to its
CSV and skips the (dataset, seed) pairs already present. `--demo` runs a quick test and writes a `*_demo.csv` file.

    cd code
    python mux_test.py 30
    python real_rules_test.py 30 --tabpfn
    python onehot_test.py 30            (add --over to repeat rare classes in training)
    python balanced_baselines.py 30 --tabpfn car monks2
    python marginal_test.py 30

TabPFN v2 weights are open. Never put an access token in the code, in a data file or in this repository.

## Which experiment uses which datasets
| Experiment | Script | Result file (`data/`) | Datasets |
|---|---|---|---|
| Main comparison (12 datasets, 30 repeats) | `paper_experiment_v3.py` | `paper_results_v3.csv` | breast cancer, wine, iris, dermatology, vertebral, CTG (development sets, `paper_experiment_v3.py`); glass, ecoli, vehicle, balance, yeast, segmentation (`more_datasets.py`). `seeds` is in `more_datasets.py` but was added later and is not in this table. |
| Robustness round (21 datasets) | `reviewer_tests.py` | `reviewer_results.csv` | the 13 original sets (the 12 above plus seeds) and 8 OpenML sets (`more_datasets2.py`): diabetes, banknote, blood, cmc, ionosphere, page-blocks, phoneme, pendigits |
| Application cases (UCS and random forest only) | `case_study_maternal.py --data student or maternal` | `case_study_numbers_student.csv`, `case_study_numbers_maternal.csv` | student dropout, maternal health risk (`more_datasets2.py`). Together with the 21 above they make the 23 datasets of the TabPFN and ES-APS tests. |
| Group-wise thresholds | `mondrian_test.py` | `mondrian_results.csv` | 13 original datasets |
| Rank score and deferral | `defer_saps_test.py`, `saps_more_test.py` | `defer_results.csv`, `saps_more_results.csv` | 13 original datasets |
| ES-APS, pooling, controls | `fair_test_v3.py`, `control_test.py`, `new_idea_test.py` | `fair_results_v3.csv`, `control_results.csv`, `new_idea_by_dataset.csv` | development and added sets |
| TabPFN v2, Dempster-Shafer, other ideas | `tabpfn_test.py`, `ds_test.py`, `new_methods_test.py`, `geom_test.py`, `locart_test.py`, `locart_cg_test.py`, `combined_test.py` | `tabpfn_results.csv`, `ds_results.csv`, `new_methods_results.csv`, `geom_results.csv`, `locart_results.csv`, `locart_cg_results.csv`, `combined_results.csv` | 23 datasets |
| XCS tuning, covariate shift, calibration size, set-size distribution | `xcs_tune_test.py`, `shift_test.py`, `calib_size_test.py`, `size_dist_test.py` | `xcs_tune_results.csv`, `shift_results.csv`, `calib_size_results.csv`, `size_dist_results.csv` | subsets stated in each script header |
| Readability, compaction, fitness pressure | `compaction_test.py`, `fitness_pilot.py` | `compaction_results.csv`, `fitness_pilot_results.csv` | 23 datasets (compaction), pilot sets (fitness) |
| Multiplexer (6, 11, 20 bits; clean and 10% noise) | `mux_test.py`, `mux_tuned.py` | `mux_results.csv`, `mux_tuned.csv` | synthetic, fresh data every run (1000 train, 500 calibration, 1000 test) |
| Real rule-based datasets, integer codes | `real_rules_test.py` | `real_rules_results.csv` | OpenML: MONK's 1-3, tic-tac-toe, krkp, car evaluation |
| Real rule-based datasets, one-hot and balanced | `onehot_test.py` | `real_rules_onehot.csv`, `real_rules_onehot_over.csv` | the same six |
| Baselines with the same class balancing | `balanced_baselines.py` | `real_rules_onehot_baselines_over.csv` | car, MONK's 2 |
| Interaction pilot (8 PMLB sets) | `interaction_test.py` | not included | five GAMETES sets, parity5+5, xd6, mofn (downloaded from PMLB) |
| Planned test on simulated interactions (Table 16, Figure 12) | `confirm_test.py --tabpfn`, then `confirm_test.py analyze`; figure: `make_figure_interactions.py` | `confirm_results.csv`, `confirm_summary.csv` | 30 simulated datasets generated by the script (2-way, 3-way, heterogeneous), 2 splits each |
| Rule-conditional thresholds (dominant rule) | `rule_conditional_test.py` | `rule_conditional_results.csv` | see script header |
| ERT diagnostic of conditional coverage | `ert_test.py` | `ert_results.csv`, `ert_rules_results.csv`, `ert_paired_tests.csv` | see script header |
| Calibration of the vote shares before the conformal step | `calibration_test.py` | `calibration_results.csv`, `calibration_results_wide.csv`, `calibration_paired_tests.csv`, `calibration_wide_paired_tests.csv` | see script header |
| Other conformal scores | `score_test.py` (add `--calib` for calibrated shares), `score_mechanism_sim.py` (simulation) | `score_results.csv`, `score_calib_results.csv`, `score_mechanism_synthetic.csv`, `score_paired_tests.csv`, `score_calib_paired_tests.csv` | see script headers |
| Rule-based score in the spirit of CONFIDERAI, on RIPPER rules (an approximation) | `confiderai_test.py` | `confiderai_results.csv`, `confiderai_paired_tests.csv` | binary datasets |
| Rare classes: thresholds by group | `rare_class_multi_test.py` (uses `rare_class_test.py`) | `rare_class_multi_results.csv`, `rare_class_results.csv`, `rare_class_multi_paired_tests.csv` | datasets with at least 4 rare classes; `rare_class_test.py`: the six rule-based sets |
| Fuzzy variants of UCS (default and tuned) | `fuzzy_lcs_test.py`, `fuzzy_tune_test.py`; votes exported by `export_votes_fuzzy.jl` and `export_votes_fuzzy_tune.jl` | `fuzzy_results.csv`, `fuzzy_paired_tests.csv` (default settings), `fuzzy_results_N2000.csv` (at most 2000 rules, six datasets), `tune_raw.csv` (both systems tuned) | needs Julia and the public jUCS and Beta4-UCS code, see script headers |
| Class-wise against marginal thresholds | `marginal_test.py` | `marginal_results.csv` | the six rule-based sets |
| Car evaluation diagnosis (3 runs) | `car_diag.py` | not included | car |

Statistics: paired two-sided Wilcoxon tests, Holm correction (`holm_recent.py`, `correction_pvalues.py`). Test sets are capped at 400 cases
in the main experiment (`MAX_TEST`) and at 1000 in the rule-based experiments. Test families were not pre-registered; counts of
corrected tests are exploratory.

## Library modules
`sens_test.py` (votes, model-free hard cases), `ucs_conformal_v2.py` (vote shares, class-wise thresholds), `rs_test_all.py` (APS and ES-APS scores),
`more_datasets.py`, `more_datasets2.py` (dataset loaders), `defer_saps_test.py` (class-wise sets with deferral), `combined_test.py` (metrics).
**`rs_test_all.py` is imported by most scripts and must be added to `code/` (copy the file that produced the results).**

## Not included
Figures are redrawn by `make_figure*.py` from the result files; the folder `figures/` holds the PDF figures of the paper.
Results of `car_diag.py`, `interp_test.py` and `sens_test.py` are printed to the screen and are not stored as files.

## License
MIT (see `LICENSE`).

## Statistical tests (supplementary tables)
- `data/tests_family_37.csv`: the 37 tests of the first family, with raw p, Holm-adjusted and Benjamini-Hochberg-adjusted p-values.
- `data/tests_family_45.csv`: the 45 later tests, with the same columns plus metric, mean difference, wins and n.
