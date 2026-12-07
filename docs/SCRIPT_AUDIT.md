# Script inventory audit

The submitted archive contained 20 Python files. All parsed successfully and all filename hash prefixes matched the SHA-256 of their original bytes. A preliminary text scan found no obvious embedded API tokens or passwords; this is not a comprehensive security audit.

Thirteen current script candidates are identified in [script_import_manifest.tsv](script_import_manifest.tsv). Seven older or recovery-related versions are excluded from primary import: FINAL_FIGURE_2_ALL_PREDICTORS, FINAL_FIGURE_2_VALIDATED, FINAL_INDIA_AMR_PUBLICATION, FINAL_MANUSCRIPT_VALIDATION (unfixed), FINAL_QC_FIGURE_2, FINAL_TEMPORAL_HEATMAPS and FINAL_VALIDATION_RECOVERY. Preserve the original archive separately.

The import preserves source bytes, including Windows-specific paths. Some scripts replace prior artwork or outputs. Do not run them against the only copy of the dataset. Figure filenames are analytical filenames; consult manuscript submission ordering before assigning panel references.

This archive does not include genome acquisition/annotation pipelines, indicator download pipelines, data, or exact dependency versions. Reproduction from raw inputs is not yet established. Upstream code licence and attribution require further review before public release.

The repository was public when inspected; no unpublished analysis script has been committed by this audit. Use the local importer only after switching to private visibility.
