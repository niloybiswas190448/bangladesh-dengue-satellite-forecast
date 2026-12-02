# 2027 district dengue outlook

These files hold the model-generated district-level outlook of dengue hospital admissions for January–December 2027, as produced by the analysis.

| Item | Value |
|---|---|
| Outcome data used | DGHS hospital admissions by district, 2022-01 to 2026-08 (forecast origin: August 2026) |
| Environmental data used | CHIRPS, MODIS and spectral indices to 2026-10 (not used by the selected model) |
| Selected model | Seasonal naive, chosen by a selection rule fixed before the outlook was produced (eligibility: hotspot F1 and Spearman ρ at least those of seasonal naive; then lowest 5–16-month WAPE) |
| Intervals | 90% split-conformal intervals from rolling-origin backtest residuals by horizon band |
| Status | Model-generated estimates, **not observed cases**; not yet compared with 2027 data |

`SHA256SUMS.txt` lists a checksum for every file in this folder. Verify with `sha256sum -c SHA256SUMS.txt` (Linux/macOS) or `Get-FileHash` (Windows).
