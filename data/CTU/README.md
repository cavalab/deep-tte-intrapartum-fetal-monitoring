# CTU-UHB external validation data

These two files are derived from the public [CTU-UHB Intrapartum
Cardiotocography Database, version 1.0.0](https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/):

- `MFM_CTU_tracings.sample_limit-all.sample_rate-025.horizon-0.max_gap_hours-18.window-full.min_length-30.tail_length-2880.missingness-none.h5`:
  552 fetal heart rate and uterine activity tracings, preprocessed to 0.25 Hz.
- `MFM_CTU_labs_test_all.parquet`: outcomes and threshold labels for all 552
  tracings. This is the full external cohort, not a held-out subset of CTU.

The timestamps are artificial preprocessing coordinates, not actual dates.
For 57 records, the label and tracing endpoint timestamps differ by up to
three seconds. The supplied evaluation uses tracing-relative landmarks.

The data is licensed separately under ODC-BY-1.0; see [LICENSE](LICENSE)
for attribution and the license link. To regenerate the data from the source,
see [the preprocessing instructions](../../preprocessing/CTU/README.md).
