"""Incremental CSV storage for one source and device clock."""

import csv
from datetime import datetime, timezone
from pathlib import Path
import tempfile


class Recording:
    def __init__(self, directory, source, protocol=None, first_phase=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        label = f"{source}-{protocol}" if protocol else source
        self.signal_file = tempfile.NamedTemporaryFile(
            mode="w", encoding="ascii", newline="", dir=directory,
            prefix=f"emotibit-{label}-{stamp}-", suffix=".csv", delete=False,
        )
        self.path = Path(self.signal_file.name)
        self.signal_writer = csv.writer(self.signal_file)
        self.events = []
        self.packet_count = 0
        self.bytes_written = 0
        self.first_ms = None
        self.last_ms = None
        self.last_assessment_ms = None
        self.first_phase = first_phase
        self.last_rated_phase = None

    def append(self, packets):
        if not packets:
            return
        self.signal_writer.writerows(packet.row for packet in packets)
        self.signal_file.flush()
        self.packet_count += len(packets)
        if self.first_ms is None:
            self.first_ms = min(packet.end_ms for packet in packets)
        self.last_ms = max(self.last_ms or 0, max(packet.end_ms for packet in packets))
        self.bytes_written = self.signal_file.tell()
        if self.first_phase is not None:
            self.mark(self.first_phase)
            self.first_phase = None

    def mark(self, phase):
        if self.last_ms is None:
            return
        event = (self.last_ms, phase)
        mode = "a" if self.events else "x"
        with self.path.with_name(self.path.stem + "_events.csv").open(mode, encoding="ascii", newline="") as stream:
            writer = csv.writer(stream)
            if not self.events:
                writer.writerow(("emotibit_timestamp_ms", "phase"))
            writer.writerow(event)
        self.events.append(event)

    def append_assessment(self, result, end_ms, stride_s):
        if self.first_ms is None or end_ms - self.first_ms < 30_000:
            return
        if self.last_assessment_ms is not None and end_ms - self.last_assessment_ms < stride_s * 1000:
            return
        phase = next((phase for stamp, phase in reversed(self.events) if stamp <= end_ms - 30_000), "")
        if any(end_ms - 30_000 < stamp < end_ms for stamp, _ in self.events) or phase == "END":
            phase = ""
        self.sidecar("predictions", {
            "window_end_ms": end_ms, "phase": phase, "state": result.state,
            "stress_score": result.score, "base_label": result.binary, "h1_label": result.h1,
            "h2_label": result.h2, "fusion_label": result.fusion,
        })
        self.last_assessment_ms = end_ms

    def append_rating(self, rating, *, once_per_phase=False):
        if self.last_ms is not None:
            current = self.events[-1] if self.events else None
            if once_per_phase and self.last_rated_phase == current:
                return
            self.sidecar("ratings", {
                "emotibit_timestamp_ms": self.last_ms,
                "phase": current[1] if current else "",
                "reported_stress_1_to_5": rating,
            })
            self.last_rated_phase = current

    def sidecar(self, suffix, row):
        path = self.path.with_name(f"{self.path.stem}_{suffix}.csv")
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)

    def close(self):
        self.signal_file.close()
        return self.path
