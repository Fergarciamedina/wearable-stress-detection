"""Shared dashboard signal windows and inference."""

from fractions import Fraction
import pickle

import numpy as np
from scipy.signal import resample_poly

from src.features.feature_extractor import FeatureExtractor


WINDOW_SECONDS = 30
PPG_TAGS = ("PG", "PI", "PR")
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


def uniform_signal(channels, tag, end, native_rate, duration=WINDOW_SECONDS):
    """Require real, near-continuous samples before rebuilding a uniform time grid."""
    samples = list(window_at(channels, end, (tag,), duration))
    if not samples or native_rate <= 0:
        raise ValueError(f"{tag} is missing.")
    _, t, data = samples[0]
    start = end - duration
    if (len(t) < duration * native_rate * 0.90
            or t[0] > start + 2 / native_rate or t[-1] < end - 2 / native_rate
            or np.max(np.diff(t), initial=0) > 3 / native_rate
            or not np.all(np.isfinite(data))):
        raise ValueError(f"{tag} needs {duration:g} seconds of continuous samples.")
    count = round(duration * native_rate)
    native_grid = start + np.arange(count) / native_rate
    return np.interp(native_grid, t, data)


def converted_signal(data, source_rate, target_rate, duration=WINDOW_SECONDS):
    ratio = Fraction(target_rate / source_rate).limit_denominator(1000)
    return resample_poly(data, ratio.numerator, ratio.denominator, padtype="line")[:round(duration * target_rate)]


def model_signal(channels, tag, end, native_rate):
    data = uniform_signal(channels, tag, end, native_rate)
    if (tag == "EA" and np.median(data) <= 0.01) or np.ptp(data) <= 1e-6:
        raise ValueError(f"{tag} is flat or has poor contact.")
    return converted_signal(data, native_rate, DEMO_RATES[tag])


def load_checkpoint(path):
    """Load a locally trained deployment checkpoint."""
    with path.open("rb") as stream:
        return pickle.load(stream)


def model_features(channels, rates, end, sensor_set):
    eda = model_signal(channels, "EA", end, rates.get("EA", 0)) if "EDA" in sensor_set else np.empty(0)
    ppg = model_signal(channels, "PG", end, rates.get("PG", 0)) if "PPG" in sensor_set else None
    return FeatureExtractor().extract_features_for_sensor_config(
        {"eda_window": eda, "bvp_window": ppg}, sensor_set
    )


def model_score(checkpoint, features):
    scaled = checkpoint["scaler"].transform(features.reshape(1, -1))
    model = checkpoint["model"]
    predictions = model.predict_proba(scaled)[0]
    return float(predictions[list(model.classes_).index(1)])


def predict(checkpoint, channels, rates, end):
    return model_score(checkpoint, model_features(channels, rates, end, checkpoint["sensor_config"]))
