"""Native EmotiBit host: UDP discovery and data, with a TCP control socket."""

from ipaddress import IPv4Address, IPv4Interface
import re
import socket
import time

import psutil


ADVERTISING_PORT = 3131
DISCOVERY_INTERVAL = 3.0
DEVICE_ID = re.compile(rb"[A-Za-z0-9][A-Za-z0-9-]{0,63}")


def lan_interfaces():
    """Find IPv4 links with broadcast enabled, excluding VPN and loopback."""
    status = psutil.net_if_stats()
    for name, addresses in psutil.net_if_addrs().items():
        if name not in status or not status[name].isup:
            continue
        for address in addresses:
            if address.family == socket.AF_INET and address.broadcast and address.netmask:
                interface = IPv4Interface(f"{address.address}/{address.netmask}")
                if not interface.ip.is_loopback:
                    yield interface


def route_address(target):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((target, ADVERTISING_PORT))
        return probe.getsockname()[0]


def hello_reply(line):
    fields = line.strip().rstrip(b"\x00").split(b",")
    if len(fields) < 10 or fields[3] != b"HH":
        return None
    labels = dict(zip(fields[6::2], fields[7::2]))
    device = labels.get(b"DI", b"")
    port = labels.get(b"DP", b"")
    if DEVICE_ID.fullmatch(device) and (port == b"-1" or port.isdigit()):
        return device.decode("ascii"), int(port)
    return None


class DirectWifiInput:
    """Discover one device on the LAN, then maintain its raw packet stream."""

    def __init__(self, device_id="", device_ip=""):
        self.device_id = device_id.strip()
        self.hint = str(IPv4Address(device_ip.strip())) if device_ip.strip() else None
        self.status = "Looking for EmotiBit on the local network"
        self.peer = None
        self.data = self.listener = self.control = None
        self.sequence = 0
        self.next_discovery = 0.0
        self.discovery_until = None
        self.last_data = 0.0
        self.last_ping = 0.0
        self.candidates = {}
        self.interfaces = []
        self.advertising = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.advertising.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            self.advertising.bind(("", 0))
            self.advertising.setblocking(False)
        except OSError:
            self.advertising.close()
            raise

    def message(self, tag, *payload):
        self.sequence = (self.sequence + 1) % 65536
        fields = (0, self.sequence, len(payload), tag, 1, 100, *payload)
        return (",".join(map(str, fields)) + "\n").encode("ascii")

    def send(self, tag, destination, *payload):
        self.advertising.sendto(self.message(tag, *payload), (destination, ADVERTISING_PORT))

    def on_lan(self, address):
        ip = IPv4Address(address)
        return any(ip in item.network and ip != item.ip for item in self.interfaces)

    def discover(self, now):
        if self.discovery_until is None:
            if now < self.next_discovery:
                return
            self.interfaces = list(lan_interfaces())
            if not self.interfaces:
                self.status = "No active IPv4 local network"
                self.next_discovery = now + DISCOVERY_INTERVAL
                return
            destinations = {str(item.network.broadcast_address) for item in self.interfaces}
            if self.hint and self.on_lan(self.hint):
                destinations.add(self.hint)
            # Small hotspots may filter broadcast discovery.
            for item in self.interfaces:
                if item.network.is_private and item.network.num_addresses <= 16:
                    destinations.update(str(peer) for peer in item.network.hosts() if peer != item.ip)
            self.candidates.clear()
            for destination in sorted(destinations):
                try:
                    self.send("HE", destination)
                except OSError:
                    continue
            self.discovery_until = now + 0.9
            self.next_discovery = now + DISCOVERY_INTERVAL

        for payload, address in self.datagrams(self.advertising):
            if address[1] != ADVERTISING_PORT or not self.on_lan(address[0]):
                continue
            for line in payload.splitlines():
                reply = hello_reply(line)
                if reply is None:
                    continue
                device, port = reply
                if self.device_id and self.device_id != device:
                    continue
                if self.hint and not self.device_id and self.hint != address[0]:
                    continue
                self.candidates[device] = (address[0], port)

        if now < self.discovery_until:
            return
        self.discovery_until = None
        if len(self.candidates) > 1:
            self.status = "Multiple EmotiBits found. Set a device ID in Connection settings."
        elif self.candidates:
            device, (address, port) = next(iter(self.candidates.items()))
            if port != -1:
                self.status = f"{device} is already connected to a host. Waiting for it to be released."
            else:
                self.connect(device, address, now)
        else:
            self.status = "No EmotiBit responded on the local network"

    @staticmethod
    def datagrams(connection):
        for _ in range(1024):
            try:
                yield connection.recvfrom(65535)
            except BlockingIOError:
                return

    def connect(self, device, address, now):
        local = route_address(address)
        if all(str(item.ip) != local for item in self.interfaces):
            self.status = "EmotiBit does not have a route through the local IPv4 network"
            return
        self.peer = address
        self.data = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.data.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 512 * 1024)
        self.data.bind((local, 0))
        self.data.setblocking(False)
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind((local, 0))
        self.listener.listen(4)
        self.listener.setblocking(False)
        self.send("EC", address, "CP", self.listener.getsockname()[1], "DP", self.data.getsockname()[1])
        self.device_id = device
        self.hint = address
        self.last_data = self.last_ping = now
        self.status = f"Opening direct connection to {device}"

    def drain_session(self, now):
        if self.control is None:
            for _ in range(4):
                try:
                    connection, address = self.listener.accept()
                except BlockingIOError:
                    break
                if address[0] != self.peer:
                    connection.close()
                    continue
                connection.setblocking(False)
                self.control = connection
                self.listener.close()
                self.listener = None
                self.status = f"Control connected to {self.device_id}. Waiting for UDP data."
                break
        if self.control is not None:
            try:
                if self.control.recv(4096) == b"":
                    self.reset("Control connection closed. Reconnecting.", now)
                    return
            except BlockingIOError:
                pass
            if now - self.last_ping >= 1.0:
                self.send("PN", self.peer, "DP", self.data.getsockname()[1])
                self.last_ping = now
        for _ in self.datagrams(self.advertising):
            pass
        data_port = self.data.getsockname()[1]
        for payload, source in self.datagrams(self.data):
            if self.control is None or source != (self.peer, data_port):
                continue
            self.last_data = now
            self.status = f"Connected directly to {self.device_id}"
            yield from payload.splitlines()
        if now - self.last_data >= 6.0:
            self.reset("No recent data. Reconnecting to EmotiBit.", now)

    def lines(self):
        now = time.monotonic()
        try:
            if self.peer is None:
                self.discover(now)
            else:
                yield from self.drain_session(now)
        except OSError as exc:
            self.reset(f"Network connection interrupted ({exc.strerror or exc}). Retrying.", now)

    def reset(self, status, now):
        for name in ("control", "listener", "data"):
            connection = getattr(self, name)
            if connection is not None:
                connection.close()
                setattr(self, name, None)
        self.peer = None
        self.discovery_until = None
        self.next_discovery = now + 1.0
        self.status = status

    def close(self):
        self.reset("Receiver stopped", time.monotonic())
        self.advertising.close()
