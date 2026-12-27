# Alumina Export

Query Al–O materials in Materials Project, extract electric field gradient (EFG) and nuclear magnetic resonance (NMR) parameters from VASP calculations, and compute smooth overlap of atomic positions (SOAP) descriptors. The package also provides model training, evaluation, and 3D phase visualization for alumina structures.

## Installation

Use Python 3.12 or later. Create a virtual environment in the project root and activate it.

Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the base package or select extras for the workflows you use.

| Workflow | Installation |
| --- | --- |
| Materials Project export and VASP extraction | `python -m pip install .` |
| SOAP descriptors | `python -m pip install '.[soap]'` |
| SOAP descriptors and machine learning | `python -m pip install '.[soap,ml]'` |
| SOAP, machine learning, and 3D phase visualization | `python -m pip install '.[soap,ml,xgboost,phase]'` |

Commands resolve default paths from the current working directory. Use `--help` on any command or subcommand to see its options.

## Export Al–O materials

`alumina-export` queries the binary Al–O chemical system. The results can include multiple Al₂O₃ phases and other Al–O stoichiometries. Set `MP_API_KEY` in your shell before running the export. [Materials Project dashboard](https://next-gen.materialsproject.org/dashboard)

```powershell
$env:MP_API_KEY = 'YOUR_API_KEY'
alumina-export --output output/alumina.json
```

```bash
export MP_API_KEY='YOUR_API_KEY'
alumina-export --output output/alumina.json
```

The default output is `alumina.json`. Each record contains the material formula and its Materials Project ID. A query with zero results produces `[]`.

```json
[
  {
    "pretty_formula": "Al2O3",
    "material_id": "mp-1143"
  }
]
```

## Extract EFG and NMR parameters

Place each material's VASP files in a directory named for its Materials Project ID. The default input root is `data/vasp/`. Use `--input-dir` to set a different root.

```text
data/vasp/
└── mp-1143/
    ├── POSCAR       # Structure used for SOAP
    ├── OUTCAR       # NMR chemical shielding
    └── EFG/
        └── OUTCAR   # Diagonalized EFG and quadrupolar parameters
```

```bash
alumina-efg
alumina-nmr
```

| Command | Default output | Columns |
| --- | --- | --- |
| `alumina-efg` | `output/efg.csv` | Material ID (`file_name`), diagonalized EFG components `v_xx`, `v_yy`, and `v_zz`, and their absolute values in V/Å² |
| `alumina-nmr` | `output/nmr.csv` | `file_name`, `atom_num`, `ori_shift`, `adj_shift`, `cq`, `cq_times`, `cq_abs`, `cqt_abs`, and `eta` |

Both commands export Al sites by default. Use `--all-atoms` to include other elements. Materials without an `EFG/` directory are skipped. NMR extraction matches sites by atom number across the two OUTCAR files and reads `ori_shift` from the `absolute, valence and core` table with the G=0 contribution. The defaults are `adj_shift = ori_shift + 555.19` and `cq_times = cq × 146.6`. Set `--shift-reference` and `--cq-factor` to use different values.

## Generate SOAP descriptors

`alumina-soap` appends feature columns named `0`, `1`, and so on while preserving the input columns and row order. The default input is `output/nmr.csv`. With `--kind efg`, it uses `output/efg.csv`. Use `--input` to select a different table and `--structure-dir` to set the root containing the material directories and POSCAR files.

Each row identifies its material through `file_name`. An `atom_num` column identifies the one-based Al site in the POSCAR and is required for NMR input. An EFG table without atom numbers must contain one row per Al site in POSCAR order for each material.

```bash
alumina-soap single --r-cut 6 --n-max 2 --l-max 4
alumina-soap sweep --r-cut 2 4 --n-max 2 3 --l-max 1 2
```

| Mode | Output |
| --- | --- |
| `single` | `output/soap_nmr.csv` or `output/soap_efg.csv`. Set `--output` to change the filename. |
| `sweep` | One CSV per parameter combination under `output/soap_sweep/`, such as `soap_nmr_r4_n3_l2.csv`. Set `--output-dir` to change the directory. |

Single-mode defaults for `r_cut`, `n_max`, and `l_max` are `6, 2, 4` for NMR and `9, 8, 7` for EFG. A sweep defaults to cutoffs from 2 to 10 Å, `n_max` from 1 to 10, and `l_max` from 1 through the corresponding `n_max`. Supplying `--l-max` uses all combinations of the supplied parameter lists.

Use `--normalize` for per-site L2 normalization. Use `--weight-m` to enable polynomial weighting with the given exponent and `--weight-c` to set its scale (default 1). The weighting radius is `r_cut`.

## Train and evaluate SOAP models

`alumina-ml` reads integer-named SOAP feature columns and selects targets by column name.

| Command | Default input | Default output |
| --- | --- | --- |
| `search` | `output/soap_sweep/` | `output/ml/soap_search.csv` |
| `train` | `output/soap_nmr.csv` | `output/ml/predictions.csv` and `output/ml/metrics.csv` |
| `tune` | `output/soap_nmr.csv` | `output/ml/model_search.csv` and `output/ml/tuned_model.joblib` |
| `normalize` | `output/soap_nmr.csv` | `output/ml/soap_normalized.csv` |
| `data-size` | `output/soap_nmr.csv` | `output/ml/data_size.csv` |
| `plot` | `output/ml/predictions.csv` | `output/ml/predictions.png` |
| `efg-eta` | `output/soap_nmr.csv` and `output/efg.csv` | `output/ml/efg_eta.csv` |
| `eta-search` | `output/soap_sweep/` | `output/ml/coord_env_eta_binning_*.csv` |
| `eta-train` | `output/soap_sweep/` | `output/ml/final_eta_bin_model_Al_IV.joblib` and its JSON summary |

### Compare SOAP configurations

`search` accepts sweep tables named `soap_nmr_r*_n*_l*.csv` or `soap_search*-*-*-*.csv`. It aligns datasets by material ID and atom number, then evaluates each configuration on the same splits. By default it runs five 20% holdouts with standard scaling and `Ridge(alpha=0.1)` for each of `adj_shift`, `cqt_abs`, and `eta`. Use `--targets` to select targets and `--repeats` to control the number of holdouts.

The report ranks configurations by mean R² for each target and includes MAE, MSE, RMSE, and NMAE. It computes RMSE as the square root of the mean MSE and normalizes MAE by the target range. NMAE is blank for constant targets.

### Fit and tune regressors

`train` defaults to an Extra Trees regressor for `eta`. It writes actual values, predictions, and residuals per site, plus metrics for the training and test sets. Use `--test-input` for an external test table or `--save-model` to save the fitted pipeline, training feature names, and target.

Set `--split material` for evaluation on unseen materials. It keeps sites with the same `file_name` together. The default `--split row` splits at the site level. Standard and Min–Max scaling are fitted on the training rows of each split.

Use `--model` to choose `extra-trees`, `random-forest`, `decision-tree`, `ridge`, `linear`, `kernel-ridge`, `gaussian-process`, `svr`, `knn`, `lasso`, or `lasso-cv`. Repeat `--model-param NAME=VALUE` to set estimator parameters.

```bash
alumina-ml search --targets eta --split material
alumina-ml train --split material --save-model output/ml/eta.joblib
alumina-ml plot --kind parity
alumina-ml tune --model extra-trees --grid 'n_estimators=[20,40]' --grid 'max_depth=[10,null]'
```

`tune` runs repeated holdout validation and refits the selected pipeline on the entire input table. Its report includes parameter values, ranks, metric means and standard deviations, and a `selected` flag. Defaults are five 20% holdouts with seed 0. Use `--test-count` for a fixed number of held-out rows or materials.

| Model with a preset grid | Default target | Grid parameters |
| --- | --- | --- |
| `ridge` | `eta` | `alpha` |
| `extra-trees` | `cqt_abs` | `max_depth`, `n_estimators`, `min_samples_split`, `min_samples_leaf` |
| `svr` | `eta` | `C`, `kernel`, `epsilon` |
| `random-forest` | `cqt_abs` | `max_depth`, `n_estimators`, `min_samples_split`, `min_samples_leaf` |

Use `--grid 'NAME=[VALUE1,VALUE2]'` to supply a grid. Repeat the option for additional parameters. Use `--jobs` for parallel search and `--refit-metric` to choose R² (default), MAE, MSE, or RMSE as the selection metric.

### Classify eta by range

`eta-search` processes each input SOAP table separately. It compares a global classifier and classifiers trained by coordination environment on the same held-out sites. Grid search uses macro F1 on training folds, with up to three folds by default. The default holdout is 20%.

The report prefix defaults to `coord_env_eta_binning`. The four CSV files contain evaluation metrics and best parameters (`*_results.csv`), test-site predictions (`*_predictions.csv`), class counts (`*_class_distribution.csv`), and confusion matrices (`*_confusion_matrices.csv`). Evaluation metrics include accuracy, macro F1, Matthews correlation coefficient, and accuracy within one bin of the true label.

Both commands accept `--eta-bins` with increasing boundaries and use zero-based labels. The default intervals are `[0, 0.25)`, `[0.25, 0.48)`, and `[0.48, 1]`. The final interval includes its upper edge. For a binary split at 0.45, use `--eta-bins 0 0.45 1`. The `adj_shift` thresholds for `Al_VI`, `Al_V`, and `Al_IV` default to 23 and 54 and can be changed with `--coord-bins`.

Supported classifiers are `lightgbm` (default), `random-forest`, `svm`, `logistic-regression`, `xgboost`, `mlp`, and `decision-tree`. Install the `xgboost` extra to use XGBoost. The default preprocessing uses standard scaling and PCA with 95% retained variance. Set `--scaler none` or `--pca-n-components none` to disable the corresponding step. For older tables with feature columns in a fixed position, use `--soap-start-col` with a zero-based column index.

Select the source table, classifier, and hyperparameters from the search report. Combine `model_params` with `best_params`, giving priority to the latter, and pass the settings with `--model-param`. Use `--coord-env all` for the global model or choose an environment such as `Al_IV` for a coordination-specific model. `eta-train` fits all usable rows in the selected environment and saves a Joblib bundle and a JSON summary. If you supply a directory for training, the selected CSVs must use the same SOAP parameters and feature columns. Use `--input` or `--pattern` to select a table from a sweep.

```bash
alumina-ml eta-search --input output/soap_sweep/soap_nmr_r4_n3_l2.csv --model lightgbm --grid 'max_depth=[5,10]' --grid 'learning_rate=[0.05,0.1]'
alumina-ml eta-train --input output/soap_sweep/soap_nmr_r4_n3_l2.csv --coord-env Al_IV --model lightgbm --model-param max_depth=10 --model-param learning_rate=0.1
```

Use values from your own search when refitting. Pass feature columns in the saved order when loading the bundle for prediction.

```python
import joblib
import pandas as pd

bundle = joblib.load("output/ml/final_eta_bin_model_Al_IV.joblib")
new_data = pd.read_csv("new_soap.csv")
labels = bundle["model"].predict(new_data[bundle["feature_cols"]])
```

### Analyze predictions and training data

- `normalize` transforms SOAP columns using `standard`, `minmax`, `l2`, or `threshold`. Threshold mode sets values below `--threshold` to zero.
- `data-size` evaluates training subsets on a fixed test set. The default test fraction is 10%, and the default training subsets span 20% to 90% of the remaining pool. Set `--fractions` and `--repeats` to control sampling.
- `plot` draws a parity plot or an actual-versus-predicted plot in site order (`--kind sites`). The site plot defaults to the first 100 test sites.
- `efg-eta` predicts `|Vxx|` and `|Vzz|` from SOAP features. It derives `|Vyy| = |Vzz| - |Vxx|` and `η = (2|Vxx| - |Vzz|) / |Vzz|`, and reports test metrics for all four quantities.

`efg-eta` aligns EFG and SOAP rows by material and atom number. Without an EFG `atom_num` column, the EFG rows must match the SOAP site count and site order for each material. Use `--zz-input` to supply a separate SOAP table with the same sites for `|Vzz|`. A zero denominator produces a blank eta value. Set `--eta-fallback` to replace undefined estimates and values outside the open interval `(0, 1)`.

```bash
alumina-ml efg-eta --predictions-output output/ml/efg_eta_predictions.csv
alumina-ml plot --input output/ml/efg_eta_predictions.csv --target eta --output output/ml/efg_eta.png
```

## Analyze and visualize alumina phases

`alumina-phase` predicts chemical shift, quadrupolar coupling, and eta bins at Al sites. It assigns phases using coordination thresholds and distances to reference ellipses. The command accepts one VASP structure with a `.vasp` extension or a directory of frames. Files named `MD-gtoa-<number>.vasp` are sorted by frame number.

Supply the trained models and scaling-reference tables under the directory passed to `--assets-dir`. The inference pipeline expects these filenames and the SOAP settings listed below.

| Relative path under the asset directory | Input | `r_cut, n_max, l_max` |
| --- | --- | --- |
| `temstorage/test/cs.pickle` | Chemical shift regressor | `2, 9, 8` |
| `temstorage/test/soap_search2-2-9-8-train1.csv` | Scaling reference for chemical shift | `2, 9, 8` |
| `temstorage/test/cq_2.joblib` | Quadrupolar coupling regressor | `4, 7, 3` |
| `temstorage/test/soap_search2-4-7-3-train1.csv` | Scaling reference for quadrupolar coupling | `4, 7, 3` |
| `save_model/final_eta_bin_model_all.joblib` | Eta model used for six-coordinate Al | `6, 5, 1` |
| `save_model/final_eta_bin_model_Al_V.joblib` | Eta model for five-coordinate Al | `6, 6, 4` |
| `save_model/final_eta_bin_model_Al_IV.joblib` | Eta model for four-coordinate Al | `2, 10, 3` |

The regressors expect features standardized using columns from the tenth column onward in each reference table. Eta classifiers must provide a Joblib bundle containing `model` and `feature_cols` and use class labels compatible with the phase rules.

```bash
alumina-phase analyze data/structures --assets-dir data/phase_assets
alumina-phase view data/structures --assets-dir data/phase_assets
alumina-phase gif data/structures --assets-dir data/phase_assets --fps 2
```

- `analyze` writes site predictions and phase assignments to `output/phase/phase_sites.csv` by default. Atom indices are one-based.
- `view` opens an interactive 3D window. Use the slider or arrow keys to change frames, Home and End to jump, P to play, and R to reset the camera. O and C toggle oxygen and the unit cell. S saves a screenshot, and E exports the current phase counts. Viewer exports go under `output/phase/` by default. Use `--output-dir` to change the location.
- `gif` writes a fixed-camera animation to `output/phase/phase_change.gif` by default. Use `--output` to choose the file, `--fps` to set the frame rate, `--zoom` to control the camera, and `--no-legend` to hide the legend.

## Development

The Python package lives under `src/alumina_export/`. Tests use mocked API responses and small local fixtures and can run offline. GitHub Actions runs the suite on Windows and Linux with Python 3.12 and 3.13.

```bash
python -m pip install -e '.[soap,ml]'
python -m unittest discover -s tests -v
```
