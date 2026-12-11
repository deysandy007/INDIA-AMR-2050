# Forecast network visualisation (2026–2050)

These supplementary plots reuse the 396 verified median ARG–indicator trajectories and 77 species–ARG combinations; no model is refitted. The direction-count TSV was transcribed from the successful local execution log and is not a copy of the full numerical source data. It contains aggregate counts only.

- Network script: [MAKE_FORECAST_NETWORKS.py](../09_supplementary_figures/MAKE_FORECAST_NETWORKS.py). This is the earlier downloadable version (Git blob 7b317dc31a9fd5bc0ce70a687dc81b5a8b883e08), functionally corresponding to the expanded Notepad script used locally; the exact bytes of the executed local version have not been inspected.
- Summary script: [MAKE_FORECAST_DIRECTION_SUMMARY.py](../09_supplementary_figures/MAKE_FORECAST_DIRECTION_SUMMARY.py). Supply `--input-dir` with the local network output directory to verify the plotted aggregate counts against the generated TSVs.
- Aggregate counts: [forecast_network_direction_counts.tsv](forecast_network_direction_counts.tsv).

Input paths under INDIA_AMR_FINAL_MANUSCRIPT: 06_STATISTICAL_RESULTS/FINAL_VALIDATION/01_All_396_verified_median_forecasts.tsv, 05_FIGURE_SOURCE_DATA/01_Indicator_source_registry.tsv, and 06_STATISTICAL_RESULTS/01_ARG_antibiotic_class_mapping.tsv. The network script checks counts and mapping completeness. Run with NumPy, pandas and Matplotlib. Exact environment versions are pending verification.

Network panel A: ECO 50 ARGs, 8 domains, 117 edges. B: KPN 27 ARGs, 7 domains, 71 edges. C: ECO 50 ARGs, 15 classes, 55 edges. D: KPN 27 ARGs, 11 classes, 35 edges. Across species, 51 distinct forecast indicators and 8 domains. Domain edges aggregate distinct predictor relationships, whereas class edges represent annotation memberships. No causal inference or independent significance test of direction is implied. Mixed denotes both increasing and decreasing trajectories, regardless of constant trajectories. Constant denotes exactly constant median forecasts, not statistical stationarity.

Generated local figures and full network TSVs have not been imported or independently inspected. Repository remains private and is not yet a complete reproducibility release.
