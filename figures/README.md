# Manuscript figures

Figures 1–6 of the article as 600 dpi PNG and vector PDF, with the scripts that draw them from the analysis outputs.

| Figure | File | Script |
|---|---|---|
| 1. Study area and dengue admissions | `Fig1_study_area` | `scripts/make_fig1.py` |
| 2. Analytical framework | `Fig2_framework` | `scripts/make_fig2.py OUT.drawio` (writes the draw.io source, as in `../figures_drawio/Fig2_framework.drawio`; export with draw.io) |
| 3. Distributed-lag associations (Model 5) | `Fig3_lag_associations` | `scripts/make_fig3.py` |
| 4. In-sample vs held-out added value | `Fig4_added_value` | `scripts/make_fig4.py` |
| 5. Short-horizon forecasts and spectral-index ablation | `Fig5_short_horizon` | `scripts/make_fig5.py` |
| 6. Rolling-origin forecast validation | `Fig6_forecast_validation` | `scripts/make_fig6.py` |
| 7. 2027 hotspot outlook | `Fig7_outlook_2027` | `scripts/make_fig7.py` |
| 8. 2027 admission volumes | `Fig8_outlook_volumes` | `scripts/make_fig8.py` |

Scripts 5–8 share `scripts/fig56_style.py` (fonts, fixed model colours, table reader).

Every plotted value is read from `outputs/` (Tables, Predictions, Diagnostics); nothing is typed in by hand.

## Running the scripts
- Python packages: matplotlib, pandas, numpy, geopandas, shapely, pyproj, python-docx, Pillow.
- Maps (Figs 1 and 6) need the district boundaries and two Natural Earth layers in `boundaries/` (see `boundaries/README.md`).
- Font: Cambria. Put the regular face as `figures/fonts/cambria_regular.ttf` (extract it from `cambria.ttc`; do not register the .ttc itself, which loads Cambria Math). The bold and italic faces are read from `C:\Windows\Fonts`. Cambria is not redistributed here.
- Run from any folder, e.g. `python figures/scripts/make_fig3.py`. Outputs are written next to the script.

Colours are colour-blind safe (Okabe–Ito) and keep one meaning across figures: rainfall blue, LST vermilion, NDVI green, NDWI sky blue; seasonal naive purple-pink, seasonal mean orange, persistence yellow.

Maps: projection WGS 84 / UTM zone 46N (EPSG:32646). Map lines delineate study areas and do not necessarily depict accepted national boundaries.
