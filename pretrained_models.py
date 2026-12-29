"""Load the selected paper checkpoints and their inference preprocessing."""
from pathlib import Path
import json

import numpy as np
import torch

from methods import Inception_classifier
from methods.competing_risks_survival import CauseSpecificCompetingDeepHitNet
from methods.marked_survival import MarkedDeepHitNet
from methods.pretrained_statistics import checkpoint_feature_stats
from train_time_to_event_models import _prediction_function, _validate_feature_stats


WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


def load_pretrained_model(name, *, device="cpu", batch_size=32, feature_stats=None):
    """Load the marked or competing-risk model and a prediction function.

    The returned pair is ``(network, predict)``. ``predict`` accepts
    ``chunks`` with shape ``[N, 900, 4]`` and the corresponding elapsed
    seconds at each chunk endpoint. Channels are TOCO, FHR, and their two
    observed-value masks. Signal values must already be forward filled; the
    prediction function adds elapsed time and applies training normalization.
    To reproduce an evaluation using another normalization, ``feature_stats``
    may supply min/max dictionaries for TOCO, FHR, and elapsed seconds. Its
    result contains a time grid in seconds and cumulative risk curves.
    """

    if name not in {"marked", "competing"}:
        raise ValueError("name must be 'marked' or 'competing'")

    if int(batch_size) < 1:
        raise ValueError("batch_size must be positive")

    config = json.loads((WEIGHTS_DIR / f"{name}_training_config.json").read_text())
    rate = float(config["sample_rate_hz"])
    thresholds = config["thresholds"]

    if feature_stats is None:
        feature_stats = checkpoint_feature_stats(config)
    feature_stats = _validate_feature_stats(feature_stats, len(config["features"]) + 1)

    channels = len(config["features"]) * 2 + 1
    encoder = Inception_classifier.make_model(
        (config["chunk_window_size"], channels), output_shape=1, **config["fit_kwargs"]
    )

    if name == "marked":
        network = MarkedDeepHitNet(encoder, len(config["cuts"]), len(thresholds))

    else:
        head = config["model"]
        network = CauseSpecificCompetingDeepHitNet(
            encoder, len(thresholds) + 1, len(config["cuts"]),
            hidden_dims=head["competing_head_hidden_dims"],
            batch_norm=head["competing_head_batch_norm"],
            dropout=head["competing_head_dropout"],
        )

    device = torch.device(device)

    network.load_state_dict(torch.load(WEIGHTS_DIR / f"{name}.pt", map_location=device, weights_only=True))
    network.to(device).eval()

    run_prediction = _prediction_function(
        network, mode=name, device=device, feature_stats=feature_stats,
        cuts=np.asarray(config["cuts"], dtype=float) * rate, sample_rate_hz=rate,
        target_names=[f"pH < {value:g}" for value in thresholds],
        inference_batch_size=int(batch_size), elapsed_time_channel=True,
        n_physiological_features=len(config["features"]),
    )

    def predict(chunks, elapsed_seconds):
        chunks = np.asarray(chunks, dtype=np.float32)

        expected = (config["chunk_window_size"], len(config["features"]) * 2)

        if chunks.ndim != 3 or chunks.shape[1:] != expected or not len(chunks):
            raise ValueError(f"chunks must have shape [N, {expected[0]}, {expected[1]}] with N > 0")

        if not np.isfinite(chunks).all():
            raise ValueError("chunks must be imputed and finite before inference")

        masks = chunks[:, :, len(config["features"]):]

        if not np.isin(masks, (0.0, 1.0)).all():
            raise ValueError("the final two channels must be binary observed-value masks")

        elapsed_seconds = np.asarray(elapsed_seconds, dtype=np.float32).reshape(-1)

        if (len(elapsed_seconds) != len(chunks) or not np.isfinite(elapsed_seconds).all()
                or (elapsed_seconds < expected[0] / rate).any()):

            raise ValueError("elapsed_seconds must contain one valid chunk endpoint per tracing")
        
        return run_prediction(chunks, elapsed_seconds)

    predict.uses_elapsed_time_feature = True

    return network, predict
