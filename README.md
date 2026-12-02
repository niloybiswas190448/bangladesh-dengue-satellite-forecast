# Significant lagged satellite associations do not guarantee forecast skill: an association-versus-prediction test for district-level dengue in Bangladesh

Data, code, outputs and a 2027 district outlook for the study of lagged satellite-derived environmental indicators and monthly dengue hospital admissions in the 64 districts of Bangladesh (2022–2026).

**Author:** Niloy Biswas, Urban and Rural Planning Discipline, Khulna University, Khulna 9208, Bangladesh (niloyurp48@gmail.com)

## What the study does
Monthly DGHS dengue admissions for all 64 districts (January 2022 – August 2026) are linked with CHIRPS rainfall, MODIS land surface temperature and NDVI, NDWI and NDBI spectral indices. Negative binomial distributed-lag non-linear panel models (lags 0–4 months; district, calendar-month and year fixed effects) are compared in-sample and on chronologically held-out years with a fixed-effects-only model, and forecasting models (seasonal baselines, ridge, random forest, XGBoost, LightGBM, LSTM, Transformer) are evaluated on 2025, January–August 2026 and 18 rolling origins (1–16-month horizons). The results are ecological associations, not causal effects, and the outcome is hospital admissions by reporting district, not incidence.

## Repository contents
| Folder | Contents |
|---|---|
| `data/` | `Research_On_Dengue.xlsx`: the compiled district-month workbook (dengue admissions from DGHS press releases; satellite and climate indicators; population density) |
| `code/` | `dengue_analysis.ipynb` (run this), `dengue_analysis.py` (same code as one script), `dengue_analysis_executed.ipynb` (with outputs); `supplementary/` scripts for three supplementary tables |
| `outputs/` | Tables (.docx), Predictions, Models, Diagnostics, Logs and Figures exactly as produced by the run; `Supplementary_tables/` |
| `forecast_2027/` | Model-generated 2027 district outlook with checksums (see its `README.md`) |
| `figures/` | Manuscript Figures 1–6 (600 dpi PNG and vector PDF) and the scripts that draw them from `outputs/` |
| `figures_drawio/` | Editable draw.io sources of the analytical framework (Fig. 2) and graphical abstract |
| `boundaries/` | How to obtain the GADM 4.1 district boundaries (not redistributed) and the Natural Earth layers used in the maps |

## Reproduce
1. Python 3.12 with: numpy 2.5.4, pandas 3.0.6, scipy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2, geopandas 1.2.0, libpysal 4.15.1, esda 2.10.0, xgboost 3.4.1, lightgbm 4.7.0, shap 0.54.1, tensorflow 2.21.0, scikit-learn, openpyxl, python-docx (`pip install -r requirements.txt`).
2. Optionally add the boundary file (see `boundaries/README.md`).
3. Run `code/dengue_analysis.ipynb` from the repository root (about 25–30 minutes on one CPU core). Random seed 2026. Outputs are written to `Dengue_Research_Outputs/` (set `DENGUE_OUT` to change).

## Data notes
- No dengue outcome for 2019–2021; November 2023 is partial and December 2023 unreported (never zero-filled or imputed).
- Dhaka city and non-city rows (2025) are summed. 152 LST cells and 2 NDWI/NDBI cells (earlier years only) were filled causally and flagged.
- The 2027 values are model-generated outlooks, not observations.

## Licences
Code: MIT (`LICENSE`). Compiled data and outputs: CC BY 4.0 (`DATA_LICENSE.md`); the underlying DGHS, CHIRPS, MODIS and BBS sources keep their own terms. GADM boundaries are not redistributed.

## Citation
See `CITATION.cff`. Article: submitted to *Science of the Total Environment*.
