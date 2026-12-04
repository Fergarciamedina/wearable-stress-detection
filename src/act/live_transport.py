"""Nonblocking inputs for Oscilloscope UDP and compatible USB packet streams."""

from glob import glob
import os
import socket
import sys
import time


UDP_ENDPOINT = ("127.0.0.1", 12346)
USB = "USB serial"
DIRECT = "Wi-Fi direct"
WIFI = "Wi-Fi (Oscilloscope fallback)"
AUTO = "Auto · USB first"


class UdpInput:
    def __init__(self, endpoint=UDP_ENDPOINT):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.socket.bind(endpoint)
            self.socket.setblocking(False)
        except OSError:
            self.socket.close()
            raise

    def lines(self):
        for _ in range(1024):
            try:
                payload = self.socket.recv(65535)
            except BlockingIOError:
                return
            yield from payload.splitlines()

    def close(self):
        self.socket.close()


def usb_ports():
    """List candidate USB callout ports for the Feather on macOS."""
    if sys.platform != "darwin":
        return []
    selected = os.environ.get("WEARABLE_EMOTIBIT_PORT")
    if selected:
        return [selected] if selected.startswith("/dev/cu.usbserial-") and os.path.exists(selected) else []
    return sorted(glob("/dev/cu.usbserial-*"))


class UsbInput:
    """Read already-enabled vendor packets without writing device commands."""

    def __init__(self):
        self.port = None
        self.fd = None
        self.pending = b""
        self.error = None
        self.next_probe = 0.0

    def connect(self):
        ports = usb_ports()
        if len(ports) != 1:
            self.error = ("Multiple USB serial devices. Set WEARABLE_EMOTIBIT_PORT to select the Feather."
                          if ports else "Feather USB serial port not detected.")
            return
        import fcntl
        import struct
        import termios

        self.port = ports[0]
        self.fd = os.open(self.port, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
        try:
            settings = termios.tcgetattr(self.fd)
            settings[0] = 0
            settings[1] = 0
            settings[2] = termios.CS8 | termios.CLOCAL | termios.CREAD
            settings[3] = 0
            # tcsetattr requires a standard baud rate even if IOSSIOSPEED was used before.
            settings[4] = settings[5] = termios.B115200
            settings[6][termios.VMIN] = 1
            settings[6][termios.VTIME] = 0
            termios.tcsetattr(self.fd, termios.TCSANOW, settings)
            fcntl.ioctl(self.fd, 0x80045402, struct.pack("I", 2_000_000))
        except termios.error as exc:
            self.close()
            raise OSError(*exc.args) from exc
        except OSError:
            self.close()
            raise
        self.error = None

    def lines(self):
        try:
            if self.fd is None:
                if time.monotonic() < self.next_probe:
                    return
                self.next_probe = time.monotonic() + 2
                self.connect()
            if self.fd is None:
                return
            for _ in range(64):
                try:
                    chunk = os.read(self.fd, 8192)
                except BlockingIOError:
                    return
                if not chunk:
                    self.close()
                    self.error = "USB serial device disconnected."
                    return
                *lines, self.pending = (self.pending + chunk).split(b"\n")
                if len(self.pending) > 65535:
                    self.pending = b""
                yield from lines
        except OSError as exc:
            self.close()
            self.error = f"Could not read the USB serial port: {exc.strerror or exc}"

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
        self.fd = None
        self.port = None
        self.pending = b""
