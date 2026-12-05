"""Local EmotiBit packet, CSV, and recording adapters."""

from collections import deque
from dataclasses import dataclass
import csv
import io
from itertools import chain
from math import isfinite
from threading import Event, RLock, Thread
import time

import numpy as np

from src.act.assessment import STRIDE_SECONDS
from src.act.direct_wifi import DirectWifiInput
from src.act.live_transport import AUTO, DIRECT, UDP_ENDPOINT, USB, WIFI, UdpInput, UsbInput
from src.act.recording import Recording


STOCK_RATES = {"EA": 15.0, **dict.fromkeys(("PI", "PG", "PR", "AX", "AY", "AZ"), 25.0)}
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
    """Prefer complete USB data and keep each recording on a single transport."""

    def __init__(self, endpoint=UDP_ENDPOINT, *, mode=AUTO, device_id="", device_ip=""):
        self.inputs = {}
        self.errors = {}
        if mode in (AUTO, USB):
            self.inputs[USB] = UsbInput()
        if mode in (AUTO, DIRECT):
            self.inputs[DIRECT] = DirectWifiInput(device_id=device_id, device_ip=device_ip)
        if mode == WIFI:
            self.inputs[WIFI] = UdpInput(endpoint)
        self.recent = {name: {} for name in self.inputs}
        self.source = None
        self.packets = deque(maxlen=9000)
        self.latest_ms = None
        self.origin_ms = None
        self.capture = None
        self.capture_stopped = False
        self.capture_error = None
        self.lock = RLock()
        self.done = Event()
        self.worker = None
        self.last_view = time.monotonic()
        self.closed = False
        self.view_latest = self.view_origin = None

    def start_background(self, rates):
        self.worker = Thread(target=self.run, args=(dict(rates),), name="emotibit-receiver", daemon=True)
        self.worker.start()

    def run(self, rates):
        try:
            while not self.done.wait(0.2):
                with self.lock:
                    if time.monotonic() - self.last_view > 90:
                        break
                    self.ingest(rates)
        finally:
            self.close_inputs()

    @staticmethod
    def has_signals(tags):
        return {"EA", "AX", "AY", "AZ"} <= tags and bool(tags & {"PI", "PG", "PR"})

    def active_tags(self, name, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            return {tag for tag, stamp in self.recent.get(name, {}).items() if now - stamp < 4}

    def poll(self, rates):
        with self.lock:
            self.last_view = time.monotonic()
            if self.worker is None:
                self.ingest(rates)
            last = self.view_latest = self.latest_ms
            origin = self.view_origin = self.origin_ms
            packets = [packet for packet in self.packets if packet.end_ms >= last - 45000]
        return packet_channels(packets, rates, origin)

    def ingest(self, rates):
        now = time.monotonic()
        batches = {}
        for name, source in self.inputs.items():
            batch = []
            for line in source.lines():
                try:
                    row = line.decode("ascii").strip().split(",")
                except UnicodeDecodeError:
                    continue
                packet = decode_row(row)
                if packet is not None:
                    batch.append(packet)
                    self.recent[name][packet.tag] = now
            batches[name] = batch

        if self.capture is None:
            ready = [name for name in self.inputs if self.has_signals(self.active_tags(name, now))]
            available = [name for name in self.inputs if self.active_tags(name, now)]
            source = next(iter(ready or available), self.source)
            if source != self.source:
                self.packets.clear()
                self.latest_ms = self.origin_ms = None
                self.source = source

        accepted = []
        for packet in batches.get(self.source, ()):
            if self.latest_ms is not None and packet.end_ms < self.latest_ms - 5000:
                self.packets.clear()
                self.latest_ms = self.origin_ms = None
                if self.capture is not None:
                    self.capture_stopped = True
                    self.capture_error = "The device clock restarted. Finish this file and start a new recording."
            if self.origin_ms is None:
                self.origin_ms = packet.end_ms - (len(packet.values) - 1) * 1000 / rates[packet.tag]
            self.packets.append(packet)
            self.latest_ms = max(self.latest_ms or 0, packet.end_ms)
            if self.capture is not None and not self.capture_stopped:
                accepted.append(packet)
        if self.capture is not None:
            try:
                self.capture.append(accepted)
            except OSError as exc:
                self.capture_stopped = True
                self.capture_error = f"Could not write the recording: {exc.strerror or exc}"

    @property
    def status(self):
        if self.active_tags(self.source):
            return "Receiving EmotiBit packets"
        return "Waiting for EmotiBit packets" if self.source is None else "Stream paused or disconnected"

    @property
    def ready_to_record(self):
        return self.has_signals(self.active_tags(self.source))

    @property
    def events(self):
        return self.capture.events if self.capture else []

    def close_inputs(self):
        with self.lock:
            if self.closed:
                return
            try:
                if self.capture is not None:
                    self.capture.close()
            finally:
                for source in self.inputs.values():
                    source.close()
                self.closed = True

    def close(self):
        self.done.set()
        if self.worker is not None:
            self.worker.join()
        else:
            self.close_inputs()

    def start_capture(self, directory, protocol=None, first_phase=None):
        with self.lock:
            if self.closed or not self.ready_to_record:
                raise ValueError("Wait for EDA, PPG and all three accelerometer axes.")
            self.capture = Recording(directory, "usb" if self.source == USB else "wifi",
                                     protocol, first_phase)
            self.capture_stopped = False
            self.capture_error = None

    def mark(self, phase):
        with self.lock:
            if self.capture and not self.closed and not self.capture_stopped and self.ready_to_record:
                self.capture.mark(phase)

    def record_assessment(self, result):
        with self.lock:
            if self.capture is not None and not self.capture_stopped and self.view_latest is not None:
                self.capture.append_assessment(result, self.view_latest, STRIDE_SECONDS)

    def record_rating(self, rating):
        with self.lock:
            if self.capture is not None and not self.capture_stopped:
                self.capture.append_rating(rating)

    def advance_guided_phase(self, current, next_phase, rating):
        with self.lock:
            if (not self.capture or self.closed or self.capture_stopped or not self.ready_to_record
                    or not self.events or self.events[-1] != current):
                raise ValueError("Wait for the sensor to reconnect, then try again.")
            self.capture.append_rating(rating, once_per_phase=True)
            self.capture.mark(next_phase)

    def finish_capture(self):
        with self.lock:
            path = self.capture.close()
            self.capture = None
            self.capture_stopped = False
            self.capture_error = None
            return path
