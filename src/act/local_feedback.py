"""Compare dashboard rules with an optional on-device language model."""

from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess
import sys
import time


def compare_feedback(result):
    if sys.platform != "darwin":
        raise ValueError("The local comparison requires Apple Foundation Models on macOS.")
    movement = {True: "high", False: "low"}.get(result.movement, "unavailable")
    base = {0: "non-stress", 1: "stress"}.get(result.binary, "unavailable")
    prompt = (
        "Write one brief, plain-language suggestion for a wearable research display. "
        "Use the assessment below as an estimate. Do not diagnose or claim that activity proves "
        "the absence of stress. If the signal is unclear, suggest checking it. "
        "If movement is high, suggest reassessing after activity. Do not invent measurements.\n"
        f"Assessment: {result.state}. Base estimate: {base}. Movement: {movement}."
    )
    started = time.perf_counter()
    process = subprocess.run(
        ["/usr/bin/swift", str(Path(__file__).with_suffix(".swift"))],
        input=prompt, text=True, capture_output=True, timeout=40,
    )
    latency_ms = round((time.perf_counter() - started) * 1000)
    if process.returncode or not process.stdout.strip():
        raise ValueError("Could not run Apple Foundation Models. Check that the local model is available.")
    return {
        "assessment": result.state,
        "rules": result.action,
        "local_model": process.stdout.strip(),
        "model": "Apple Foundation Models system language model",
        "os_version": platform.mac_ver()[0],
        "temperature": 0.2,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "latency_ms": latency_ms,
        "api_cost_usd": 0,
        "prompt": prompt,
    }
