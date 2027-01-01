# CKD detection and severity staging: leakage-aware comparison and test interface

Final term project. Four models (Random Forest, XGBoost, SVM, Logistic Regression) are compared for chronic kidney disease (CKD) detection and five-class severity staging (S0-S4) on two datasets (UCI CKD, 400 patients; clinical cohort, 1,659 patients). The main protocol fits **every preprocessing step inside each training fold** (KNN imputation, scaling, SMOTE), so test folds contain only real patients. The project also tests CTGAN augmentation, statistics (McNemar, Wilcoxon, Friedman, Holm), nested cross-validation, SHAP explanations and age-wise results.

> Research prototype. It is trained on public data without external validation and is **not** a medical device.

## Repository content
| Path | Content |
|---|---|
| `README.md`, `requirements.txt`, `data_dictionary.md`, `experiment_log.csv` | Documentation, packages, variables, logged results |
| `src/app.py` | **Test interface** (enter values, get "Not CKD" or "CKD + stage") |
| `src/train_final_model.py` | Recreates the saved models in `models/` |
| `src/run_notebook.py` | Runs a notebook from the command line (full or `--quick`) |
| `src/check_data.py` | Data audit of the cohort (class balance, GFR vs creatinine check) |
| `notebooks/01_ckd_uci_and_cohort_experiments.ipynb` | UCI experiments (Part I) and cohort experiments (Part II) |
| `notebooks/02_clinical_cohort_experiments.ipynb` | Cohort experiments incl. age-wise analysis |
| `models/` | `ckd_rf_pipeline.joblib` (detector), `ckd_stage_xgb_pipeline.joblib` (stages), `model_card.json` |
| `data/` | `chronic_kidney_disease.arff` (UCI, public), `Chronic_Kidney_Dsease_data.csv` (cohort) |

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```
Python 3.10+ is recommended. `sdv` (CTGAN) and `shap` are optional; the notebooks skip those parts if they are missing.

## 1. Test interface (for the teacher)
```bash
python src/train_final_model.py --quick     # only if models/ is empty (about 10 s)
streamlit run src/app.py
```
Open the address shown in the terminal (normally http://localhost:8501).
1. Type the test values, or use the **Quick examples** in the sidebar. **Leave unknown fields empty**: missing numeric values are filled by the **KNN imputer (k = 5) fitted on the training patients**, missing categories by the most frequent training value. The page lists every value that was imputed.
2. Click **Predict**. The result is *Not CKD* or *CKD with stage S1-S4* (S1 mild, S2 moderate, S3 severe, S4 end-stage range; these are creatinine-based proxy classes, not KDIGO stages), with the CKD probability.
3. The **Batch (CSV)** tab scores a file of patients (columns as in `data_dictionary.md`).


### Example results (tested)
| Input | Result |
|---|---|
| Sidebar example "healthy patient" (all 24 values) | **Not CKD**, CKD probability about 0% |
| Sidebar example "CKD patient" (all 24 values) | **CKD**, stage **S3** (severe), probability about 100% |
| Sidebar example "CKD patient, many values missing" (only age, creatinine, hemoglobin, albumin, hypertension) | **CKD**, stage **S3**; the missing values are listed as KNN-imputed |
| Only age 35, creatinine 0.8, hemoglobin 15 | **Not CKD**, with the warning "Only 3 values entered: the result is very uncertain" |

### Troubleshooting
- `streamlit: command not found`: run `pip install -r requirements.txt` in the active environment, or use `python -m streamlit run src/app.py`.
- `FileNotFoundError ... models/ckd_rf_pipeline.joblib`: run `python src/train_final_model.py --quick` once.
- A different Python/scikit-learn version than the saved model: delete `models/*.joblib` and run `python src/train_final_model.py`.
- The page does not open: browse to `http://localhost:8501`, or start with `streamlit run src/app.py --server.port 8600`.

## 2. Quick mode (about 5 minutes)
```bash
python src/run_notebook.py --quick
```
Uses 1 CV repeat and skips CTGAN, nested tuning and SHAP. Plots and tables are saved in `outputs/quick/`. For the cohort notebook add `--notebook notebooks/02_clinical_cohort_experiments.ipynb`.

## 3. Full run (30-60 minutes; CTGAN needs `sdv`)
```bash
python src/run_notebook.py
python src/run_notebook.py --notebook notebooks/02_clinical_cohort_experiments.ipynb
```
Or open a notebook in Jupyter and choose *Restart & Run All*. Switches (`N_REPEATS`, `RUN_CTGAN`, `RUN_NESTED_TUNING`, `RUN_SHAP`) are in each notebook's first code cell. All plots use a white background and are saved at 300 dpi in `plots/`, tables in `results/`.

## 4. Recreate the saved models
```bash
python src/train_final_model.py        # also prints leakage-free 10-fold accuracy (detector, stage model)
```
Seed 42 everywhere. Detector: KNN imputation + scaling + SMOTE + Random Forest (100 trees). Stage model: KNN imputation + scaling + XGBoost (100 trees).

## Main results (UCI, leakage-free)
| Model | Preprocessing before split | Within-fold pipeline |
|---|---|---|
| RF | 99.2% | 99.1% |
| XGB | 98.4% | 98.5% |
| SVM | 99.0% | 97.4% |
| LR | 99.0% | 96.8% |

CTGAN augmentation lowered accuracy to 69-74%; the synthetic data were of poor quality (real-vs-synthetic AUC 0.995). On the 1,659-patient cohort (91.9% CKD) balanced accuracy was 54-75%. Details: `experiment_log.csv`.

## Reproducibility and honesty notes
- Results can differ slightly between library versions (mainly Random Forest). Numbers in `experiment_log.csv` come from executed notebooks; re-run to regenerate them.
- In the cohort file GFR is unrelated to serum creatinine (correlation about 0.00), which does not happen in real patients; it is used as a stress test, not as clinical validation (`python src/check_data.py`).
- No credentials, keys or patient identifiers are stored in this repository.
