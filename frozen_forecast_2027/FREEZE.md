# Frozen prospective forecast for 2027

These files are the district-level dengue admission outlook for January–December 2027 exactly as produced by the analysis, archived **before any 2027 dengue data existed**, so that it can later be evaluated prospectively against observed DGHS admissions.

| Item | Value |
|---|---|
| Outcome data used | DGHS hospital admissions by district, 2022-01 to 2026-08 (forecast origin: August 2026) |
| Environmental data used | CHIRPS, MODIS and spectral indices to 2026-10 (not used by the selected model) |
| Forecast generated | 2026-11-14 (analysis run finished) |
| Archived (frozen) | 2026-12-02, git tag `v1.0.0-frozen-2027` |
| Selected model | Seasonal naive, chosen by a selection rule fixed before the forecast was made (eligibility: hotspot F1 and Spearman ρ at least those of seasonal naive; then lowest 5–16-month WAPE) |
| Intervals | 90% split-conformal intervals from rolling-origin backtest residuals by horizon band |
| Status | Model-generated estimates, **not observed cases**, not validated against 2027 data |

`SHA256SUMS.txt` lists checksums of every frozen file. Verify with `sha256sum -c SHA256SUMS.txt` (Linux/macOS) or `Get-FileHash` (Windows). Any later evaluation should use these files unchanged.
