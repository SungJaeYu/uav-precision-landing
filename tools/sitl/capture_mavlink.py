"""Record outbound companion MAVLink on the Linux SITL loopback."""

import argparse
import csv
import ctypes
import json
import signal
import socket
import struct
import time

from pathlib import Path
from pymavlink.dialects.v20 import common

# Linux ARM64 socket ABI, as used by the pinned SITL container.
SO_TIMESTAMPNS = 35
SOL_PACKET = 263
PACKET_STATISTICS = 6
SO_ATTACH_FILTER = 26


def filter_companion(capture):
    """Apply classic BPF before packets enter the capture socket queue."""
    class Instruction(ctypes.Structure):
        _fields_ = [("opcode", ctypes.c_ushort), ("yes", ctypes.c_ubyte),
                    ("no", ctypes.c_ubyte), ("value", ctypes.c_uint)]

    class Program(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("instructions", ctypes.POINTER(Instruction))]

    instructions = (Instruction * 11)(
        Instruction(0x30, 0, 0, 0xFFFFF004),  # Linux skb packet type
        Instruction(0x15, 0, 8, socket.PACKET_OUTGOING),
        Instruction(0x28, 0, 0, 12),  # Ethernet frame protocol
        Instruction(0x15, 0, 6, 0x0800),  # IPv4
        Instruction(0x30, 0, 0, 23),  # IP protocol
        Instruction(0x15, 0, 4, socket.IPPROTO_UDP),
        Instruction(0xB1, 0, 0, 14),  # IP header length
        Instruction(0x48, 0, 0, 14),  # UDP source port after IP header
        Instruction(0x15, 0, 1, 14540),
        Instruction(0x06, 0, 0, 65535),  # Accept
        Instruction(0x06, 0, 0, 0),
    )
    program = Program(len(instructions), instructions)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.setsockopt(capture.fileno(), socket.SOL_SOCKET, SO_ATTACH_FILTER,
                       ctypes.byref(program), ctypes.sizeof(program)) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, "could not install companion MAVLink capture filter")


def monotonic_offset_ns():
    estimates = []
    for _ in range(3):
        before = time.monotonic_ns()
        realtime = time.time_ns()
        after = time.monotonic_ns()
        estimates.append(((before + after) // 2 - realtime, (after - before + 1) // 2))
    return min(estimates, key=lambda estimate: estimate[1])


def record(output):
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    with socket.socket(socket.AF_PACKET, socket.SOCK_RAW, 0) as capture:
        filter_companion(capture)
        capture.setsockopt(socket.SOL_SOCKET, SO_TIMESTAMPNS, 1)
        capture.bind(("lo", 3))
        capture.settimeout(0.05)
        initial_offset, initial_error = monotonic_offset_ns()
        started = time.monotonic()
        max_clock_error_ns = initial_error
        with (output / "mavlink.csv").open("x", newline="") as velocity_file, (
            output / "commands.csv").open("x", newline="") as command_file:
            velocity = csv.writer(velocity_file)
            commands = csv.writer(command_file)
            base = ["monotonic_s", "target_port", "sequence", "kernel_realtime_ns"]
            velocity.writerow(base + ["mask", "vx", "vy", "vz", "frame", "system", "component"])
            commands.writerow(base + ["command", "system", "component"])
            (output / "mavlink.ready").touch()
            while True:
                try:
                    frame, ancillary, _, address = capture.recvmsg(65535, socket.CMSG_SPACE(16))
                except TimeoutError:
                    if stopping:
                        break
                    continue
                if address[2] != socket.PACKET_OUTGOING or len(frame) < 34:
                    continue
                if frame[12:14] != b"\x08\x00" or frame[23] != socket.IPPROTO_UDP:
                    continue
                offset = 14 + 4 * (frame[14] & 15)
                if len(frame) < offset + 8:
                    continue
                source, target, length, _ = struct.unpack_from("!HHHH", frame, offset)
                if source != 14540:
                    continue
                timestamp = next((value for level, option, value in ancillary
                                  if level == socket.SOL_SOCKET and option == SO_TIMESTAMPNS), None)
                if timestamp is None:
                    raise RuntimeError("missing kernel receive timestamp")
                seconds, nanos = struct.unpack("@ll", timestamp)
                now_offset, uncertainty = monotonic_offset_ns()
                max_clock_error_ns = max(max_clock_error_ns, uncertainty,
                                         abs(now_offset - initial_offset) + initial_error)
                realtime_ns = seconds * 10**9 + nanos
                monotonic = (realtime_ns + now_offset) / 10**9
                messages = common.MAVLink(None).parse_buffer(frame[offset + 8:offset + length])
                for message in messages or []:
                    if message.get_srcSystem() != 245:
                        continue
                    prefix = [monotonic, target, message.get_seq(), realtime_ns]
                    destination = [getattr(message, "target_system", None),
                                   getattr(message, "target_component", None)]
                    if message.get_msgId() == 84:
                        velocity.writerow(prefix + [message.type_mask, message.vx, message.vy,
                                                    message.vz, message.coordinate_frame]
                                          + destination)
                    elif message.get_msgId() == 76:
                        commands.writerow(prefix + [message.command] + destination)
        _, dropped = struct.unpack("II", capture.getsockopt(SOL_PACKET, PACKET_STATISTICS, 8))
        (output / "mavlink-capture.json").write_text(json.dumps({
            "started_monotonic_s": started,
            "stopped_monotonic_s": time.monotonic(),
            "kernel_dropped_packets": dropped,
            "clock_uncertainty_s": max_clock_error_ns / 10**9,
        }) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    record(parser.parse_args().output)
