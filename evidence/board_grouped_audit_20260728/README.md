# Board-grouped integrity audit (28 July 2026)

These files were copied without changing their contents from the archived
`JEI_reproducibility_package_20260728_v2.tar.gz`. The archived board-group
manifest is byte-for-byte identical to the manifest in this repository. The
audit therefore describes the same 6,360/535/528 board-grouped split used in
the final matched-partition study.

`audit_report.json` and `audit_summary.txt` record the split inventory,
training-only defect-size summaries, and checks for cross-split exact-file,
decoded-pixel, basename, near-duplicate, and filename-derived source-group
overlap. The accompanying small CSV files are the corresponding exception
lists; a header-only file means that check found no exceptions.

The source archive also contains a per-box measurement table. It is not
redistributed here because it is derived from third-party annotations and is
not necessary to interpret the aggregate audit. This audit predates the
matched image-random control and must not be treated as an audit of that
control. A clean hash audit alone is not proof of independence at the level of
original physical PCBs; the grouping claim is based on the dataset-provided
`light_XX` source identifiers.
