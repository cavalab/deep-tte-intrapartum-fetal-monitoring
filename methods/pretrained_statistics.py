"""Training normalization for the selected paper models.

The marked and competing-risk models share these statistics. The order is
toco, fetal heart rate, then elapsed time in seconds. They do not apply to the
last-hour classifier or to other independently trained checkpoints.
"""

FEATURE_STATS = [
    {"min": 1.0, "max": 127.0},
    {"min": 30.0, "max": 220.0},
    {"min": 0.0, "max": 172804.0},
]

SAMPLE_RATE_HZ = 0.25
MODEL_KEYS = {
    "0755ce23f7abbe2e": "marked",
    "ecdf2964f2024674": "competing",
}


def checkpoint_feature_stats(config):
    """Return the statistics for a checkpoint's training configuration."""
    known_mode = MODEL_KEYS.get(config.get("training_key"))
    if known_mode is not None:
        if (config.get("mode") != known_mode or config.get("features") != ["toco", "fecg"]
                or not config.get("elapsed_time_channel")):
            raise ValueError("Checkpoint configuration does not match the selected model statistics")
        return [dict(entry) for entry in FEATURE_STATS]
    if config.get("feature_stats"):
        return config["feature_stats"]
    raise ValueError("Checkpoint training feature_stats are missing from its training configuration")


def checkpoint_sample_rate(config):
    """Return the training sample rate when it is known."""
    rate = config.get("sample_rate_hz")
    if config.get("training_key") in MODEL_KEYS:
        if rate is not None and float(rate) != SAMPLE_RATE_HZ:
            raise ValueError("Checkpoint configuration has an unexpected training sample rate")
        return SAMPLE_RATE_HZ
    return rate
