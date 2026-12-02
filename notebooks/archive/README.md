# Archive

Earlier working notebooks and notes, kept unchanged for the record. They are not part of
the submission path. The final work is in [`Data_and_Reference_Set.ipynb`](../Data_and_Reference_Set.ipynb)
(data and labeling) and [`Final_Benchmark.ipynb`](../Final_Benchmark.ipynb) (results), with the
code in [`../pipeline/`](../pipeline/).

These notebooks were written for Google Colab and read data from a team Google Drive, so
they cannot be re-run from this repository. Their saved outputs are preserved.

Credit below comes from the git history and from the notebooks' own headings. Check it
against what each teammate actually did.

| File | Contents | Added by (git) | Where it lives now |
|---|---|---|---|
| `Ursa_Space_1D.ipynb` |
`  |Milestone 1, Week2 NoData cropping, winsorization and HSV cloud rule; Task 3 baseline models; Task 4 engineered features; Task 5 EDA; Milestone 2 evaluation-set rules; the shared pipeline skeleton; Otsu HSV; dark-channel prior | Aqila Nasiry (first commit, 23 Sep), then team consolidation | `pipeline/` (base interface, HSV, Otsu, DCP, shared scoring); `pipeline/engineered_features.py` (Task 4 feature code); the EDA in section 7 of the data notebook |
| `Aqila_Milestone1_Satellite_Data_Preprocessing_&_HSV_Cloud_Detection.ipynb` | Standalone notebook documenting Week 2 Maxar Hurricane Helene preprocessing (valid-pixel bounding-box NoData cropping, 2nd–98th percentile Winsorization, HSV cloud vs. bright-ground disambiguation) and the 9-part Task 3 tabular ML pipeline (flexible RGB/NIR feature extraction, leak-free `StandardScaler`/`OneHotEncoder` train-test splits, Random Forest baseline classification, Gini feature importance analysis, and 2D spatial cloud mask reconstruction). | Aqila Nasiry | `pipeline/` (HSV interface) & `pipeline/engineered_features.py` |
| `Aqila_Milestone2_Eval_Set_Builder.ipynb` | Standalone notebook for Milestone 2 evaluation dataset generation: recursive Maxar GeoTIFF discovery, valid-pixel center-cropping to uniform 1024×1024 `dev`/`test` evaluation chips, tightened HSV cloud heuristic (`brightness > 0.72`, `saturation < 0.20`), standardized `uint8` protocol mask encoding (`0` = Ground, `1` = Cloud, `255` = Ignore/NoData), and labeling/scoring rules. | Aqila Nasiry | `Data_and_Reference_Set.ipynb` & `data/` protocol |
| `EDA.ipynb` | Exploratory analysis of the seven engineered features on the nine Helene tiles | Samanvitha Paderthi (1 Oct) | Section 7 of `Data_and_Reference_Set.ipynb`, copied unchanged. The same cells are in `Ursa_Space_1D.ipynb`, where they were first uploaded by Lisa Wilder (30 Sep) because of Colab upload trouble. The EDA is Samanvitha's work |
| `Zahraa_HOT_Baseline.ipynb` | HOT-style haze score (blue - 0.5 x red) prototype and exploratory thresholds | Zahraa Al-Naami (27 Oct) | The HOT formula and parameters in `pipeline/methods/hot.py`, with a dev-selected threshold |
| `Copy_of_Zahraa_HOT_Baseline_ready.ipynb` | The same notebook extended with a fitted HOT calibration: a clear-sky line fitted on dev reviewed-clear pixels, a dev threshold sweep, and test results | Zahraa Al-Naami (8 Nov, branch `zahraa-hot-baseline`) | `pipeline/evaluate_hot.py --calibrate`, the supporting row "HOT (clear-sky line fit)" in `Final_Benchmark.ipynb`, and `outputs/hot_fitted_benchmark/` |
| `Nov2StatusCheck.md` | Working notes from the 2 Nov status check: label review, leakage-safe split, preprocessing and model-selection recommendations | n/a | Reflected in the dev/test split and the shared evaluation code |

Within `Ursa_Space_1D.ipynb`, the Otsu method also appears in Harshita Kumari's
"OTSU and HSV tests" branch (PR #19), and the dark-channel prior was developed on the
`feat/dark-channel-prior` branch.

## Not carried into the benchmark

`Ursa_Space_1D.ipynb` Parts 4 to 9 train a Random Forest on per-pixel features from one tile
and plot its feature importances. Its labels are the brightness/saturation heuristic, which
is computed from features the model is given (the notebook reports F1 1.0000), so it was
not compared against the reviewed reference labels. The notebook's text also mentions an
XGBoost model, but no XGBoost code was run.
