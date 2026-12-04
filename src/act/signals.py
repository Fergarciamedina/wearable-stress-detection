"""Shared dashboard signal windows and inference."""

from fractions import Fraction
import pickle

import numpy as np
from scipy.signal import resample_poly

from src.features.feature_extractor import FeatureExtractor


WINDOW_SECONDS = 30
DEMO_RATES = {"EA": 4, "PG": 64}


def physionet_channels(session):
    channels = {}
    for tag, signal_key, rate_key in (("EA", "eda_signal", "eda_fs"), ("PG", "bvp_signal", "bvp_fs"),
                                      ("AX", "acc_signal", "acc_fs")):
        values = session[signal_key]
        if not len(values):
            continue
        offset = session.get(f"{rate_key[:-3]}_offset_s", 0)
        timestamps = offset + np.arange(len(values)) / session[rate_key]
        if tag == "AX":
            for axis, samples in zip(("AX", "AY", "AZ"), values.T / 64.0):
                channels[axis] = (timestamps, samples)
        else:
            channels[tag] = (timestamps, values)
    return channels


def window_at(channels, end, tags, duration=WINDOW_SECONDS):
    start = end - duration
    for tag in tags:
        if tag in channels:
            times, values = channels[tag]
            left, right = np.searchsorted(times, [start - 1e-8, end - 1e-8])
            yield tag, times[left:right], values[left:right]


def model_signal(channels, tag, end, native_rate):
    """Check a full window and match the sample grid expected by the saved model."""
    samples = list(window_at(channels, end, (tag,)))
    if not samples:
        raise ValueError(f"{tag} is missing.")
    _, t, data = samples[0]
    start = end - WINDOW_SECONDS
    if (len(t) < WINDOW_SECONDS * native_rate * 0.90
            or t[0] > start + 2 / native_rate or t[-1] < end - 2 / native_rate
            or np.max(np.diff(t), initial=0) > 3 / native_rate
            or not np.all(np.isfinite(data))):
        raise ValueError(f"{tag} needs a continuous {WINDOW_SECONDS}-second window.")
    if (tag == "EA" and np.median(data) <= 0.01) or np.ptp(data) <= 1e-6:
        raise ValueError(f"{tag} is flat or has poor contact.")
    target_rate = DEMO_RATES[tag]
    count = round(WINDOW_SECONDS * native_rate)
    native_grid = start + np.arange(count) / native_rate
    uniform_data = np.interp(native_grid, t, data)
    ratio = Fraction(target_rate / native_rate).limit_denominator(1000)
    return resample_poly(uniform_data, ratio.numerator, ratio.denominator)[:WINDOW_SECONDS * target_rate]


def load_checkpoint(path):
    """Load a locally trained deployment checkpoint."""
    with path.open("rb") as stream:
        return pickle.load(stream)


def predict(checkpoint, channels, rates, end):
    sensor_set = checkpoint["sensor_config"]
    eda = model_signal(channels, "EA", end, rates["EA"]) if "EDA" in sensor_set else np.empty(0)
    ppg = model_signal(channels, "PG", end, rates["PG"]) if "PPG" in sensor_set else None
    features = FeatureExtractor().extract_features_for_sensor_config(
        {"eda_window": eda, "bvp_window": ppg}, sensor_set
    )
    scaled = checkpoint["scaler"].transform(features.reshape(1, -1))
    model = checkpoint["model"]
    predictions = model.predict_proba(scaled)[0]
    return float(predictions[list(model.classes_).index(1)])
