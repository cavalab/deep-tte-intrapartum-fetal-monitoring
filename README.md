# Deep time-to-event intrapartum fetal monitoring

This repository contains the code used for the paper's deep time-to-event models for intrapartum fetal monitoring.
It trains an InceptionTime encoder with marked and competing-risk DeepHit objectives, evaluates fixed clinical landmarks, and supports external evaluation on the public CTU-UHB cohort.

The selected model weights and public CTU-UHB data are included. The private
study cohort and model-selection results are not included.

## Setup

Dependencies are defined in `pyproject.toml`.

```bash
uv sync
```

For notebooks, install the optional notebook dependencies:

```bash
uv sync --extra notebook
```

## Data

Training requires the following private artifacts in `data/` (or paths passed
on the command line):

- an HDF5 tracing store, typically named
  `MFM_tracings.sample_limit-all.sample_rate-025...h5`;
- `MFM_labs_train.parquet` and `MFM_labs_test.parquet`;
- `train_val_test_splits_extended.csv` with `PID` and `fold` columns.

Preprocessed public CTU-UHB tracings and outcomes are included under
[`data/CTU/`](data/CTU/README.md). They are licensed separately under
[ODC-BY-1.0](data/CTU/LICENSE). To download and regenerate them from PhysioNet:

```bash
bash preprocessing/CTU/get_data.sh
python preprocessing/CTU/preprocess_ctu.py
```

The preprocessing command writes CTU artifacts under `data/`. It requires the
`wfdb` package; install it in the active environment if needed.

## Train InceptionTime

Run the reproducible default training configuration:

```bash
scripts/run_inceptiontime.sh
```

It writes checkpoints, training configuration sidecars, and evaluation files
to `pretrained/inceptiontime/`. Override private file locations and common
settings with environment variables, for example:

```bash
DATA_DIR=/path/to/data GPU=1 EPOCHS=20 scripts/run_inceptiontime.sh
```

## Run the CTG baselines

The paper also reports two 1 Hz baselines. Both scripts fit on the private
cohort and then apply the saved model bundle to CTU-UHB without refitting:

```bash
scripts/run_ctg_fri_cox_1hz.sh
scripts/run_xgboost_figo_ctg_cox_1hz.sh
```

These expect the 1 Hz private trace store and labels in `data/`. Override
`TRACE_FILE`, `RESULTS_ROOT`, `CTU_TRACE_FILE`, and the other path variables in
the scripts when your private files live elsewhere. The FRI baseline requires
`scikit-survival`; the FIGO-feature baseline additionally uses `xgboost`.

For a full architecture and sampling sweep, preview the generated jobs first:

```bash
uv run --active python submit_jobs.py run_config \
  --config experiments/official_experiment.yml \
  --print_only true
```

Set scheduler-specific `account` and `partition` values in a local copy of the
experiment configuration before creating or submitting batch scripts. To run a
sweep as local processes, pass `--local true`.

## Load the selected models

Load the marked or competing-risk model and its prediction function:

```python
from pretrained_models import load_pretrained_model

network, predict = load_pretrained_model("marked")  # or "competing"
# curves = predict(chunks, elapsed_seconds)
```

`chunks` are one-hour, 0.25 Hz windows with shape `[N, 900, 4]`: TOCO, fetal
heart rate, and their two binary observed-value masks. Signals must be forward
filled before inference; `elapsed_seconds` contains each window's end time
since tracing start. The prediction function adds the elapsed-time channel and
uses the fixed training statistics in `methods/pretrained_statistics.py`.
It returns delivery and pH-threshold cumulative risks on a time grid in seconds.

The last-hour classifier has a separate loader:

```python
from pretrained_models import load_terminal_classifier

classifier, predict_classifier = load_terminal_classifier()
# probabilities = predict_classifier(tracings)
```

`tracings` has shape `[N, 901, 2]`, with TOCO and fetal heart rate sampled at
0.25 Hz over one hour, including both endpoints. The predictor fills missing
values and applies the recovered per-time-point training scalers. It returns
seven probabilities per tracing; see [`weights/README.md`](weights/README.md)
for their order and the required privacy review. The scaler file is currently
kept local and ignored by Git until that review is complete.

## External validation demo

Run [`notebooks/ctu_checkpoint_demo.ipynb`](notebooks/ctu_checkpoint_demo.ipynb)
to load both time-to-event models and evaluate them on the included CTU data.
It computes a retrospective AUROC and ROC curves for 20 minutes before the
tracing end, treating that end as delivery. It does not save or include
patient-level results.

```bash
uv run jupyter lab notebooks/ctu_checkpoint_demo.ipynb
```

The returned `network` is a standard PyTorch module. For fine-tuning, use the
same input preprocessing and outcome definitions, a separate training and
validation cohort, and the corresponding marked or competing-risk loss in
`methods/`. For example, freeze the encoder and set up an optimizer for the
outcome heads:

```python
import torch

network, _ = load_pretrained_model("marked")
for parameter in network.encoder.parameters():
    parameter.requires_grad = False
network.train()
network.encoder.eval()  # keep the frozen encoder's batch-normalization statistics
optimizer = torch.optim.Adam(
    (p for p in network.parameters() if p.requires_grad), lr=1e-4
)
```

The inference function runs without gradients. The optimizer setup above does
not train the model; see [the fine-tuning example](docs/fine_tuning.md) for a
training pass using the original preprocessing and marked loss.

The external-validation notebook
`postprocessing/external_model_auroc_comparison.ipynb` runs this checkpoint
evaluation for the private final-selection archive and builds the paper table.
Its classifier adapter uses the recovered 901-point scalers. The public demo
above does not require that archive.
For baseline bundles, use the companion command-line evaluator:

```bash
uv run --active python postprocessing/postprocess_ctu_baselines.py \
  --model-file results_ctg_baselines_1hz/ctg_only_fri_cox/ctg_fri_cox_model.pkl \
  --model-file results_ctg_baselines_1hz/xgboost_figo_ctg_cox/xgboost_ctg_model.pkl \
  --trace-file data/MFM_CTU_tracings.sample_limit-all.sample_rate-100.horizon-0.max_gap_hours-18.window-full.min_length-30.tail_length-2880.missingness-none.h5 \
  --test-labels data/MFM_CTU_labs_test_all.parquet \
  --output-dir results_final_model_selection_external_ctu/baselines
```

## Postprocess model selection and figures

From the repository root, run `postprocessing/model_selection.ipynb` first. It selects the best completed
configuration in each model family and packages the selected metrics,
predictions, histories, and checkpoints under `final_model_selection/`. Then
run `notebooks/paper_figures.ipynb` to generate the paper figures from that
selection archive.

## Repository layout

- `train_time_to_event_models.py`: training and evaluation command-line entry
  point.
- `methods/`: InceptionTime and survival-model implementations.
- `time_to_event_data.py`: streaming HDF5 chunks and labels.
- `time_to_event_evaluation.py`: landmark and bootstrap evaluation.
- `preprocessing/CTU/`: public CTU-UHB download and conversion.
- `postprocessing/`: checkpoint replay and baseline external-evaluation tools.
- `postprocessing/external_model_auroc_comparison.ipynb`: CTU
  external-validation evaluation and AUROC table generation.
- `postprocessing/model_selection.ipynb`: model selection and packaging of the
  artifacts consumed by `paper_figures.ipynb`.
- `notebooks/paper_figures.ipynb`: paper figure generation from selected
  artifacts.
- `experiments/`: reproducible sweep configuration.

## Reference

The InceptionTime classifier is an independent implementation of the
architecture described in Ismail Fawaz et al., *InceptionTime: Finding AlexNet
for Time Series Classification* (2020),
[doi:10.1007/s10618-020-00710-y](https://doi.org/10.1007/s10618-020-00710-y).

## Licensing

The original project code, documentation, and model weights are licensed under
[CC BY-NC 4.0](LICENSE). The included CTU-UHB data is licensed separately under
[ODC-BY-1.0](data/CTU/LICENSE). See [LICENSING.md](LICENSING.md) for details.
