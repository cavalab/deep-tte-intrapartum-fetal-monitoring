# Fine-tune the marked model

The example below makes one training pass over a separately supplied cohort.
Replace the three paths with your own 0.25 Hz tracing store, label file, and
`PID,fold` split CSV. Keep validation and test patients out of the training
fold. The output is saved under the ignored `results/` directory.

The model keeps its original delivery-time grid, pH thresholds, input
channels, and normalization. This example uses the marked DeepHit delivery
loss and masked pH loss; it does not fit or evaluate the terminal classifier.

```python
import json
from pathlib import Path

import numpy as np
import torch
from pycox.preprocessing.label_transforms import LabTransDiscreteTime

import utils
from methods.marked_survival import MarkedDeepHitSingle
from methods.pretrained_statistics import FEATURE_STATS
from pretrained_models import load_pretrained_model
from time_to_event_data import RandomChunkLoader, lab_metadata

trace_file = "path/to/tracings.sample_rate-025.h5"
label_file = "path/to/labs_train.parquet"
splits_file = "path/to/train_val_test_splits.csv"

config = json.loads(Path("weights/marked_training_config.json").read_text())
rate = utils.infer_sample_rate_hz(trace_file)
if not np.isclose(rate, config["sample_rate_hz"]):
    raise ValueError("The pretrained model requires 0.25 Hz tracings.")
frame, thresholds = lab_metadata(trace_file, label_file, chunk_window_size=900)
if not np.allclose(thresholds, config["thresholds"]):
    raise ValueError("The label thresholds must match the pretrained model.")
folds = utils.load_patient_splits(splits_file)
train_frame = frame.loc[frame.PID.map(folds) == "Train"].copy()
if train_frame.empty:
    raise ValueError("No tracing is assigned to the Train fold.")

cuts_in_samples = np.asarray(config["cuts"], dtype=float) * rate
loader = RandomChunkLoader(
    trace_file, train_frame, features=config["features"],
    chunk_window_size=config["chunk_window_size"], batch_size=32,
    labtrans=LabTransDiscreteTime(cuts_in_samples), target_kind="marked",
    training=True, feature_stats=FEATURE_STATS, sample_rate_hz=rate,
    elapsed_time_channel=True, missingness_indicator_channels=True,
    missing_data_method="ffill", chunk_missingness_max_fraction=0.30,
)
network, _ = load_pretrained_model("marked")
optimizer = torch.optim.Adam(network.parameters(), lr=1e-4)
learner = MarkedDeepHitSingle(
    network, optimizer, device="cpu", duration_index=cuts_in_samples,
    alpha=0.5, sigma=0.2, mark_loss_weight=1.0,
)
network.train()
for batch in loader:
    optimizer.zero_grad()
    loss = learner.compute_metrics(batch)["loss"]
    loss.backward()
    optimizer.step()

Path("results").mkdir(exist_ok=True)
torch.save(network.state_dict(), "results/marked_finetuned.pt")
```

To reload the tuned weights for inference, use the original architecture and
normalization:

```python
network, predict = load_pretrained_model("marked")
network.load_state_dict(torch.load("results/marked_finetuned.pt", map_location="cpu", weights_only=True))
network.eval()
# curves = predict(chunks, elapsed_seconds)
```

Use a separate validation fold for model selection and an untouched test cohort
for evaluation. This one-pass example does not perform early stopping or select
a learning rate. For competing risks, use `target_kind="competing"` and the
`PartialLabelDeepHit` loss instead of the marked loss.
