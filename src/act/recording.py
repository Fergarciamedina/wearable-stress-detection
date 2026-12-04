"""Incremental CSV storage for one source and device clock."""

import csv
from datetime import datetime, timezone
from pathlib import Path
import tempfile


class Recording:
    def __init__(self, directory, source, protocol=None):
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
        self.last_ms = None

    def append(self, packets):
        if not packets:
            return
        self.signal_writer.writerows(packet.row for packet in packets)
        self.signal_file.flush()
        self.packet_count += len(packets)
        self.last_ms = max(self.last_ms or 0, max(packet.end_ms for packet in packets))
        self.bytes_written = self.signal_file.tell()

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

    def close(self):
        self.signal_file.close()
        return self.path
