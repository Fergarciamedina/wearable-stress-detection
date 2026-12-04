"""Local EmotiBit packet, CSV, and recording adapters."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import io
from itertools import chain
from math import isfinite
from pathlib import Path
import socket
import tempfile
import time

import numpy as np


STOCK_RATES = {"EA": 15.0, **dict.fromkeys(("PI", "PG", "PR", "AX", "AY", "AZ"), 25.0)}
UDP_ENDPOINT = ("127.0.0.1", 12346)
PHASES = ("REST", "STRESS_TASK", "RECOVERY", "EXERCISE", "END")


@dataclass(frozen=True)
class Packet:
    end_ms: float
    number: int
    tag: str
    values: tuple
    row: tuple


def decode_row(row):
    """Read a vendor SD/UDP row, ignoring packets outside the displayed channels."""
    if len(row) < 7 or row[3] not in STOCK_RATES:
        return None
    try:
        end_ms, number, count = float(row[0]), int(row[1]), int(row[2])
        values = tuple(map(float, row[6:]))
    except ValueError:
        return None
    if not isfinite(end_ms) or end_ms < 0 or count != len(values) or not all(map(isfinite, values)):
        return None
    return Packet(end_ms, number, row[3], values, tuple(row))


def open_csv_files(files, rates):
    """Read one raw packet export or one set of DataParser per-channel exports."""
    packets = []
    parsed_tags = set()
    layout = None
    for content in files:
        rows = csv.reader(io.StringIO(content.decode("utf-8-sig")))
        first = next((row for row in rows if row), None)
        if first is None:
            continue
        parsed = "EmotiBitTimestamp" in first and "TypeTag" in first
        if layout is not None and (layout != parsed or not parsed):
            raise ValueError("Choose one raw recording or one group of DataParser exports from the same session.")
        layout = parsed
        if parsed:
            idx = {name: first.index(name) for name in ("EmotiBitTimestamp", "PacketNumber", "DataLength", "TypeTag")}
            tag = first[-1]
            if tag not in rates:
                continue
            if tag in parsed_tags:
                raise ValueError(f"More than one file for {tag}. Select exports from a single session.")
            parsed_tags.add(tag)
            groups = {}
            for row in rows:
                if len(row) != len(first) or row[idx["TypeTag"]] != tag:
                    continue
                key = (row[idx["EmotiBitTimestamp"]], row[idx["PacketNumber"]], row[idx["DataLength"]])
                groups.setdefault(key, []).append(row[-1])
            for (stamp, number, count), values in groups.items():
                packet = decode_row([stamp, number, count, tag, "1", "100", *values])
                if packet:
                    packets.append(packet)
        else:
            for row in chain((first,), rows):
                packet = decode_row(row)
                if packet:
                    packets.append(packet)
    if not packets:
        raise ValueError("No valid EDA, PPG, or accelerometer packets were found.")
    origin_ms = min(packet.end_ms - (len(packet.values) - 1) * 1000 / rates[packet.tag] for packet in packets)
    return packet_channels(packets, rates, origin_ms), origin_ms


def read_events(content, origin_ms):
    rows = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    if rows.fieldnames != ["emotibit_timestamp_ms", "phase"]:
        raise ValueError("Use the events CSV from the same live capture.")
    events = [(float(row["emotibit_timestamp_ms"]), row["phase"]) for row in rows]
    if any(not isfinite(stamp) or phase not in PHASES for stamp, phase in events):
        raise ValueError("The events file has an invalid time or phase.")
    return [((stamp - origin_ms) / 1000, phase) for stamp, phase in sorted(events)]


def packet_channels(packets, rates, origin_ms=None):
    """Restore each channel at its own rate on a shared device clock."""
    if not packets:
        return {}
    if origin_ms is None:
        origin_ms = min(p.end_ms - (len(p.values) - 1) * 1000 / rates[p.tag] for p in packets)
    channels = {}
    seen = set()
    for packet in sorted(packets, key=lambda item: item.end_ms):
        key = (packet.tag, packet.end_ms, packet.number)
        if key in seen:
            continue
        seen.add(key)
        end = (packet.end_ms - origin_ms) / 1000
        times = end + np.arange(1 - len(packet.values), 1) / rates[packet.tag]
        t, v = channels.setdefault(packet.tag, ([], []))
        # Packet times are quantized and adjacent packets can slightly overlap.
        first = np.searchsorted(times, t[-1] + 1e-8, side="right") if t else 0
        t.extend(times[first:])
        v.extend(packet.values[first:])
    return {tag: (np.asarray(t), np.asarray(v)) for tag, (t, v) in channels.items()}


class LiveReceiver:
    """Drain the local Oscilloscope UDP output on each dashboard refresh."""

    def __init__(self, endpoint=UDP_ENDPOINT):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.socket.bind(endpoint)
            self.socket.setblocking(False)
        except OSError:
            self.socket.close()
            raise
        self.packets = deque(maxlen=9000)
        self.last_received = None
        self.latest_ms = None
        self.origin_ms = None
        self.capture = None
        self.capture_stopped = False
        self.events = []

    def poll(self, rates):
        for _ in range(1024):
            try:
                payload = self.socket.recv(65535)
            except BlockingIOError:
                break
            for line in payload.decode("ascii", errors="replace").splitlines():
                packet = decode_row(line.split(","))
                if packet is None:
                    continue
                if self.latest_ms is not None and packet.end_ms < self.latest_ms - 5000:
                    # A new device clock cannot share the previous rolling window.
                    self.packets.clear()
                    self.latest_ms = None
                    self.origin_ms = None
                    self.capture_stopped = self.capture is not None
                if self.origin_ms is None:
                    self.origin_ms = packet.end_ms - (len(packet.values) - 1) * 1000 / rates[packet.tag]
                self.packets.append(packet)
                self.latest_ms = max(self.latest_ms or 0, packet.end_ms)
                self.last_received = time.monotonic()
                if self.capture is not None and not self.capture_stopped:
                    self.capture.append(packet)
                    self.capture_stopped = len(self.capture) >= 150_000
        return packet_channels(self.packets, rates, self.origin_ms)

    @property
    def status(self):
        if self.last_received is None:
            return "Waiting for EmotiBit packets"
        return "Receiving EmotiBit packets" if time.monotonic() - self.last_received < 4 else "Stream paused or disconnected"

    def close(self):
        self.socket.close()

    def start_capture(self):
        self.capture = []
        self.capture_stopped = False
        self.events.clear()

    def mark(self, phase):
        if self.capture and not self.capture_stopped:
            self.events.append((self.latest_ms, phase))

    def save_capture(self, directory, *, protocol=None):
        if not self.capture:
            raise ValueError("The capture contains no signal packets.")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        prefix = f"emotibit-{protocol}-{stamp}-" if protocol else f"emotibit-{stamp}-"
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=directory,
                                         prefix=prefix, suffix=".csv", delete=False) as stream:
            capture_path = Path(stream.name)
            csv.writer(stream).writerows(packet.row for packet in self.capture)
        if self.events:
            events_path = capture_path.with_name(capture_path.stem + "_events.csv")
            with events_path.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("emotibit_timestamp_ms", "phase"))
                writer.writerows(self.events)
        self.capture = None
        self.capture_stopped = False
        return capture_path
