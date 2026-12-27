#!/usr/bin/env python3
"""Stdlib-only continuing-input tests and latency probe for Granite half-streaming.

Drives the Loom native recognition continuing stream through the
`loom.stream.v1` WebSocket host (`loom-serve-voice` reference server, or any
compatible host) with the Granite model card loaded from the `streaming` /
`streaming_cpu` preset. Also works against the cold `default` / `cpu` presets
for commit-final comparison.

Usage:
  # Full conformance/golden suite for a streaming server:
  python3 test/streaming_asr.py --suite --host 127.0.0.1 --port 18130 \
      --model ibm-granite/granite-speech-5.0-470m-turboctc

  # Single-stream measurement (JSON on stdout):
  python3 test/streaming_asr.py --measure --host 127.0.0.1 --port 18130 \
      --model ibm-granite/granite-speech-5.0-470m-turboctc \
      --wav scratch/audio/bench_long_20s.wav --chunk-frames 320 \
      --realtime --json-out scratch/stream_long20.json
"""

import argparse
import base64
import hashlib
import json
import math
import os
import select
import socket
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent.parent
MODEL = "ibm-granite/granite-speech-5.0-470m-turboctc"
STREAM_BLOCK_FRAMES = 163840  # 128 encoder tokens * 1280 samples (10.24 s)
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


# --- Minimal WebSocket client (mirrors loom-serve-voice/scripts/moonshine_smoke.py)


class WsClient:
    def __init__(self, host, port, timeout=60.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(timeout)
        self.buffer = bytearray()
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        request = (
            "GET /v1/stream HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self.sock.sendall(request)
        while b"\r\n\r\n" not in self.buffer:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("connection closed during handshake")
            self.buffer.extend(chunk)
        head, _, rest = bytes(self.buffer).partition(b"\r\n\r\n")
        self.buffer = bytearray(rest)
        if not head.startswith(b"HTTP/1.1 101"):
            raise RuntimeError(f"handshake failed: {head!r}")
        expected = base64.b64encode(
            hashlib.sha1((key + WS_GUID).encode("ascii")).digest()
        ).decode("ascii")
        if f"Sec-WebSocket-Accept: {expected}".encode("ascii") not in head:
            raise RuntimeError("bad Sec-WebSocket-Accept")

    def close(self):
        if self.sock is not None:
            try:
                self._send_frame(0x8, b"")
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def _send_frame(self, opcode, payload):
        header = bytearray([0x80 | opcode])
        length = len(payload)
        if length <= 125:
            header.append(0x80 | length)
        elif length <= 0xFFFF:
            header.append(0x80 | 126)
            header.extend(struct.pack(">H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack(">Q", length))
        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def send_text(self, obj):
        self._send_frame(0x1, json.dumps(obj, separators=(",", ":")).encode())

    def send_binary(self, data):
        self._send_frame(0x2, data)

    def _read_exact(self, count):
        while len(self.buffer) < count:
            chunk = self.sock.recv(max(4096, count - len(self.buffer)))
            if not chunk:
                raise RuntimeError("connection closed")
            self.buffer.extend(chunk)
        out = bytes(self.buffer[:count])
        del self.buffer[:count]
        return out

    def read_message(self):
        while True:
            b0, b1 = self._read_exact(2)
            fin = b0 & 0x80
            opcode = b0 & 0x0F
            masked = b1 & 0x80
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._read_exact(8))[0]
            if masked:
                raise RuntimeError("server frame unexpectedly masked")
            payload = self._read_exact(length) if length else b""
            if opcode == 0x8:
                return "close", payload
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode == 0x1:
                return "text", payload.decode("utf-8")
            if opcode == 0x2:
                return "binary", payload
            if not fin:
                raise RuntimeError("unexpected fragmented server frame")
            return None, payload


def make_audio_frame(start_frame, pcm16le):
    header = struct.pack("<BBBB IQ", 1, 1, 1, 1, 16000, start_frame)
    return header + pcm16le


# --- WAV fixtures (PCM16 or IEEE float32, 16 kHz mono) --------------------


def read_wav_pcm16(path):
    data = Path(path).read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise RuntimeError(f"{path}: not a RIFF/WAVE file")
    offset = 12
    fmt = None
    payload = None
    while offset + 8 <= len(data):
        chunk_id = data[offset:offset + 4]
        chunk_size = struct.unpack("<I", data[offset + 4:offset + 8])[0]
        body = data[offset + 8:offset + 8 + chunk_size]
        if chunk_id == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif chunk_id == b"data":
            payload = body
            break
        offset += 8 + chunk_size + (chunk_size & 1)
    if fmt is None or payload is None:
        raise RuntimeError(f"{path}: missing fmt/data chunk")
    tag, channels, rate, _, _, bits = fmt
    if channels != 1 or rate != 16000:
        raise RuntimeError(
            f"{path}: fixtures must be 16 kHz mono (got {rate} Hz {channels} ch)")
    if len(payload) % (bits // 8) != 0:
        raise RuntimeError(f"{path}: truncated sample payload")
    if tag == 1 and bits == 16:
        frames = len(payload) // 2
        return payload, frames
    if tag == 3 and bits == 32:
        count = len(payload) // 4
        out = bytearray(count * 2)
        for i in range(count):
            value = struct.unpack_from("<f", payload, i * 4)[0]
            if not math.isfinite(value):
                raise RuntimeError(f"{path}: non-finite fixture sample")
            value = max(-1.0, min(1.0, value))
            sample = int(round(value * 32767.0))
            struct.pack_into("<h", out, i * 2, sample)
        return bytes(out), count
    if tag == 1 and bits == 32:
        raise RuntimeError(f"{path}: 32-bit integer PCM is not supported")
    raise RuntimeError(f"{path}: unsupported WAV format tag={tag} bits={bits}")


# --- Streaming stream execution ------------------------------------------


def run_stream(host, port, model, pcm16, frames, *, chunk_frames=320,
               realtime=False, cancel_after_frames=None, send_eof=True,
               timeout=300.0, request_id=None, open_only=False,
               send_raw_tail=None, outputs=("transcript",)):
    """Runs one loom.stream.v1 stream and returns a result dict."""
    client = WsClient(host, port, timeout=timeout)
    started = time.monotonic()
    if request_id is None:
        request_id = f"granite-{int(started * 1000000)}"
    client.send_text({
        "type": "stream.open",
        "request_id": request_id,
        "model": model,
        "outputs": list(outputs),
        "input": {"sample_rate": 16000, "channels": 1, "format": "pcm16le"},
    })

    opened = None
    opened_at = None
    initial_credit = None
    credit_available = 0
    credit_granted_total = 0
    sent_frames = 0
    eof_sent = False
    eof_sent_at = None
    cancel_sent = False
    cancel_sent_at = None
    first_audio_at = None
    block_end_at = None
    first_block_credit_at = None
    completed = None
    terminal = None
    error_message = None
    events = []
    last_seq = 0
    first_event_at = None
    finished_at = None
    send_tail = send_raw_tail
    pace_origin = None
    frames_effective = lambda: frames

    try:
        while terminal is None:
            now = time.monotonic()
            if opened is not None and open_only:
                terminal = "opened"
                break
            made_progress = False
            if opened is not None and not cancel_sent and not eof_sent:
                if (cancel_after_frames is not None and
                        sent_frames >= cancel_after_frames):
                    client.send_text({"type": "cancel", "reason": "test cancel"})
                    cancel_sent = True
                    cancel_sent_at = time.monotonic()
                else:
                    if realtime and pace_origin is None and \
                            sent_frames < frames_effective():
                        pace_origin = time.monotonic()
                    while (sent_frames < frames_effective() and
                           credit_available >= 1):
                        if (cancel_after_frames is not None and
                                sent_frames >= cancel_after_frames):
                            break
                        now = time.monotonic()
                        if realtime:
                            due = pace_origin + sent_frames / 16000.0
                            if now < due:
                                break
                        count = min(chunk_frames,
                                    frames_effective() - sent_frames,
                                    credit_available)
                        if cancel_after_frames is not None:
                            count = min(count, cancel_after_frames -
                                        sent_frames)
                        chunk = pcm16[sent_frames * 2:
                                      (sent_frames + count) * 2]
                        send_time = time.monotonic()
                        client.send_binary(make_audio_frame(sent_frames, chunk))
                        if first_audio_at is None:
                            first_audio_at = send_time
                        sent_frames += count
                        credit_available -= count
                        made_progress = True
                        if (block_end_at is None and
                                sent_frames >= min(STREAM_BLOCK_FRAMES,
                                                   frames_effective())):
                            block_end_at = send_time
                    if (sent_frames >= frames_effective() and
                            send_tail is not None and credit_available >= 1):
                        send_time = time.monotonic()
                        client.send_binary(
                            make_audio_frame(sent_frames, send_tail))
                        sent_frames += len(send_tail) // 2
                        send_tail = None
                        made_progress = True
                    elif (sent_frames >= frames_effective() and
                          send_tail is None and send_eof and not eof_sent):
                        client.send_text({"type": "input.eof"})
                        eof_sent = True
                        eof_sent_at = time.monotonic()
                        if first_audio_at is None:
                            first_audio_at = eof_sent_at
                        made_progress = True

            wait = 0.0 if made_progress else 0.05
            if opened is not None and realtime and not eof_sent and not cancel_sent:
                if pace_origin is None:
                    pace_origin = time.monotonic()
                due = pace_origin + sent_frames / 16000.0
                wait = max(0.0, min(0.05, due - time.monotonic()))
            if client.buffer:
                wait = 0.0
            readable = bool(client.buffer)
            if not readable:
                readable = bool(select.select([client.sock], [], [], wait)[0])
            if not readable:
                continue
            kind, payload = client.read_message()
            now = time.monotonic()
            if kind == "close":
                terminal = "closed"
                break
            if kind != "text":
                continue
            message = json.loads(payload)
            msg_type = message.get("type")
            if msg_type == "opened":
                opened = message
                opened_at = now
                credit_available = 0
            elif msg_type == "input.credit":
                frames_credit = int(message["frames"])
                if initial_credit is None:
                    initial_credit = frames_credit
                credit_available += frames_credit
                credit_granted_total += frames_credit
                consumed = credit_granted_total - (initial_credit or 0)
                if (first_block_credit_at is None and block_end_at is not None and
                        consumed >= min(STREAM_BLOCK_FRAMES, frames_effective())):
                    first_block_credit_at = now
                if initial_credit is None:
                    initial_credit = frames_credit
            elif msg_type == "transcript":
                seq = int(message["seq"])
                last_seq = max(last_seq, seq)
                if first_event_at is None:
                    first_event_at = now
                events.append({
                    "seq": seq,
                    "segment_id": message.get("segment_id"),
                    "revision": message.get("revision"),
                    "final": message.get("final"),
                    "text": message.get("text", ""),
                    "begin_frame": message.get("begin_frame"),
                    "end_frame": message.get("end_frame"),
                })
                client.send_text({"type": "events.ack", "up_to_seq": last_seq})
            elif msg_type in ("activity", "observation"):
                seq = int(message["seq"])
                last_seq = max(last_seq, seq)
                client.send_text({"type": "events.ack", "up_to_seq": last_seq})
            elif msg_type == "completed":
                completed = message
                finished_at = now
                terminal = "completed"
            elif msg_type == "cancelled":
                terminal = "cancelled"
                error_message = message.get("reason")
                finished_at = now
            elif msg_type == "error":
                terminal = "error"
                error_message = message
                finished_at = now
            elif msg_type == "pong":
                pass
    finally:
        client.close()

    result = {
        "terminal": terminal,
        "opened": opened is not None,
        "opened_at_ms": mono(started, opened_at),
        "stream_id": opened.get("stream_id") if opened else None,
        "limits": opened.get("limits") if opened else None,
        "input_frames": frames,
        "transcript": completed.get("transcript", "") if completed else None,
        "events": events,
        "completed": completed,
        "error": error_message,
        "timings_ms": {
            "open_ms": mono(started, opened_at),
            "first_audio_ms": mono(started, first_audio_at),
            "eof_to_event_ms": mono(eof_sent_at, first_event_at),
            "eof_to_final_ms": mono(eof_sent_at, finished_at),
            "first_audio_to_final_ms": mono(first_audio_at, finished_at),
            "block_end_to_credit_ms": mono(block_end_at, first_block_credit_at),
            "eof_to_credit_ms": None,
            "open_to_final_ms": mono(started, finished_at),
        },
        "stream_sent_frames": sent_frames,
        "eof_sent": eof_sent,
    }
    return result


def mono(start, end):
    return None if start is None or end is None else round((end - start) * 1000.0, 3)


def run_retry(host, port, model, pcm16, frames, *, timeout=300.0, **kwargs):
    """Retries admission when the single resident row is still retiring."""
    deadline = time.monotonic() + timeout
    while True:
        result = run_stream(host, port, model, pcm16, frames,
                            timeout=timeout, **kwargs)
        error = result.get("error")
        if (result["terminal"] == "error" and isinstance(error, dict) and
                error.get("retryable") and time.monotonic() < deadline):
            time.sleep(0.05)
            continue
        return result


# --- Word metrics ---------------------------------------------------------


def normalize_words(text):
    tokens = []
    for word in text.lower().split():
        cleaned = "".join(ch for ch in word if ch.isalnum() or ord(ch) > 127)
        if cleaned:
            tokens.append(cleaned)
    return tokens


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def wer(reference, hypothesis):
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / len(ref)


def word_distance(a, b):
    return levenshtein(normalize_words(a), normalize_words(b))


# --- Fixture resolution ---------------------------------------------------


def resolve_fixture(relative):
    for base in (WORKSPACE, ROOT):
        candidate = base / relative
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"fixture {relative!r} not found under {WORKSPACE} or {ROOT}")


def load_manifest():
    manifest = json.loads((ROOT / "test" / "bench_cases.json").read_text())
    cases = {}
    for case in manifest["cases"]:
        cases[case["name"]] = case
    return cases


# --- Suite ----------------------------------------------------------------


def run_suite(args):
    manifest = load_manifest()
    golden = json.loads((ROOT / "test" / "streaming_golden.json").read_text())
    host, port, model = args.host, args.port, args.model
    failures = []

    def check(name, condition, detail=""):
        if condition:
            print(f"PASS {name}" + (f": {detail}" if detail else ""))
        else:
            print(f"FAIL {name}: {detail}")
            failures.append((name, detail))

    def stream(wav_path, chunk_frames=320, **kwargs):
        pcm16, frames = read_wav_pcm16(wav_path)
        return run_retry(host, port, model, pcm16, frames,
                         chunk_frames=chunk_frames,
                         timeout=args.timeout, **kwargs)

    def fixture_wav(name):
        return resolve_fixture(
            golden["fixtures"][name].get("wav", manifest[name]["wav"]))

    # 1. Fixture outputs + packet-boundary invariance.
    fixture_results = {}
    for case_name, spec in golden["fixtures"].items():
        wav = fixture_wav(case_name)
        transcripts = {}
        for chunk in spec["chunk_frames"]:
            result = stream(wav, chunk)
            if result["terminal"] != "completed":
                check(f"{case_name} chunk={chunk} completed", False,
                      f"terminal={result['terminal']} error={result['error']}")
                continue
            transcripts[chunk] = result["transcript"]
            event_ok = bool(result["events"]) and all(
                e["final"] is True for e in result["events"]) and \
                result["events"][-1]["end_frame"] == result["input_frames"]
            check(f"{case_name} chunk={chunk} framing", event_ok,
                  f"events={result['events']}")
        if not transcripts:
            continue
        unique = set(transcripts.values())
        check(f"{case_name} chunk invariance", len(unique) == 1,
              f"variants={transcripts}")
        text = next(iter(unique))
        fixture_results[case_name] = text
        if "exact" in spec:
            check(f"{case_name} golden exact", text == spec["exact"],
                  f"got={text!r} expected={spec['exact']!r}")
        if "reference" in spec:
            value = wer(spec["reference"], text)
            check(f"{case_name} golden WER", value <= spec["word_wer_max"] + 1e-9,
                  f"WER={value:.4f} max={spec['word_wer_max']} text={text!r}")
        if "golden_words" in spec:
            check(f"{case_name} golden words",
                  normalize_words(text) == spec["golden_words"],
                  f"got={normalize_words(text)}")

    # 2. Partial windows, exact block boundary, and EOF drain paths.
    long_wav = fixture_wav("long_20s")
    long_pcm, long_frames = read_wav_pcm16(long_wav)
    block = STREAM_BLOCK_FRAMES
    partial_specs = golden["partial_windows"]
    partial_results = {}
    for spec in partial_specs:
        name = spec["name"]
        if "slice_frames" in spec:
            pcm16 = long_pcm[:spec["slice_frames"] * 2]
            frames = spec["slice_frames"]
        elif "silence_frames" in spec:
            frames = spec["silence_frames"]
            pcm16 = b"\x00\x00" * frames
        else:
            pcm16 = long_pcm[:spec["frames"] * 2]
            frames = spec["frames"]
        result = run_retry(host, port, model, pcm16, frames,
                           chunk_frames=spec.get("chunk_frames", 320),
                           timeout=args.timeout)
        partial_results[name] = result
        if result["terminal"] != "completed":
            check(f"partial {name} completed", False,
                  f"terminal={result['terminal']} error={result['error']}")
            continue
        ok = (result["events"] and result["events"][-1]["final"] is True and
              result["events"][-1]["end_frame"] == frames)
        if "exact" in spec:
            ok = ok and result["transcript"] == spec["exact"]
        if "golden_words" in spec:
            ok = ok and normalize_words(result["transcript"]) == spec["golden_words"]
        if "reference" in spec:
            ok = ok and wer(spec["reference"], result["transcript"]) <= spec["word_wer_max"]
        if "same_as" in spec:
            ok = ok and result["transcript"] == fixture_results.get(spec["same_as"])
        if "same_as_partial" in spec:
            ok = ok and result["transcript"] == partial_results.get(
                spec["same_as_partial"], {}).get("transcript")
        check(f"partial {name}", ok,
              f"transcript={result['transcript']!r} events={result['events']}")

    # 3. Protocol guard before native admission: malformed text and unknown
    # model are rejected without occupying the resident stream slot, and a
    # later stream still succeeds.
    short_wav = fixture_wav("short_1s")
    short_pcm, short_frames = read_wav_pcm16(short_wav)
    bad_results = []
    for label, payload in [
        ("malformed-json", "this is not json"),
        ("unknown-model", json.dumps({
            "type": "stream.open",
            "request_id": "guard-unknown",
            "model": "no-such-model",
            "outputs": ["transcript"],
            "input": {"sample_rate": 16000, "channels": 1,
                      "format": "pcm16le"},
        })),
    ]:
        client = WsClient(host, port, timeout=args.timeout)
        bad_result = None
        try:
            client._send_frame(0x1, payload.encode())
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if client.buffer or select.select([client.sock], [], [], 0.1)[0]:
                    kind, reply = client.read_message()
                    if kind == "close":
                        bad_result = bad_result or {"terminal": "closed"}
                        break
                    if kind == "text":
                        message = json.loads(reply)
                        if message.get("type") == "error":
                            bad_result = message
                            break
        finally:
            client.close()
        bad_results.append((label, bad_result))
        check(f"guard {label} rejected",
              bad_result is not None and
              (bad_result.get("type") == "error" or
               bad_result.get("terminal") == "closed"),
              f"result={bad_result}")
    after_guard = run_retry(host, port, model, short_pcm, short_frames,
                            chunk_frames=320, timeout=args.timeout)
    check("guard recovery stream",
          after_guard["terminal"] == "completed" and
          after_guard["transcript"] == golden["fixtures"]["short_1s"]["exact"],
          f"terminal={after_guard['terminal']} text={after_guard['transcript']!r}")

    # 4. Sequential reset and no cross-stream leakage on the reused resident
    # row: short -> med -> asr -> short with different chunk sizes.
    sequence = [
        ("short", short_wav, 320, golden["fixtures"]["short_1s"]["exact"]),
        ("med", fixture_wav("med_8s"), 317, fixture_results.get("med_8s")),
        ("asr", fixture_wav("asr_en"), 1600, fixture_results.get("asr_en")),
        ("short2", short_wav, 1600, golden["fixtures"]["short_1s"]["exact"]),
    ]
    for label, wav, chunk, expected in sequence:
        result = stream(wav, chunk)
        check(f"reset/leak {label}",
              result["terminal"] == "completed" and
              (expected is None or result["transcript"] == expected),
              f"terminal={result['terminal']} text={result['transcript']!r} "
              f"expected={expected!r}")

    # 5. EOF completion on empty stream.
    empty = run_retry(host, port, model, b"", 0, chunk_frames=320,
                      timeout=args.timeout)
    check("empty stream EOF",
          empty["terminal"] == "completed" and empty["transcript"] == "" and
          empty["events"] and empty["events"][-1]["end_frame"] == 0,
          f"terminal={empty['terminal']} text={empty['transcript']!r} "
          f"events={empty['events']}")

    # 6. Cancel mid-stream (kept last: this loom-serve-voice host releases the
    # native resident row only on a subsequent service advance, so terminal
    # cancelled/error connections are validated without a recovery stream in
    # the same process; loom-serve's global advance handles it).
    cancel_tmp = long_pcm[:80000 * 2]
    cancelled = run_retry(host, port, model, cancel_tmp, 80000,
                          chunk_frames=320, cancel_after_frames=40000,
                          timeout=args.timeout)
    check("cancel mid-stream", cancelled["terminal"] == "cancelled",
          f"terminal={cancelled['terminal']} error={cancelled['error']}")

    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all Granite half-streaming checks passed")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18130)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--wav", default="")
    parser.add_argument("--chunk-frames", type=int, default=320)
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--open-only", action="store_true")
    args = parser.parse_args()
    if args.suite:
        return run_suite(args)
    if args.measure:
        if not args.wav:
            raise SystemExit("--measure requires --wav")
        wav_path = Path(args.wav)
        if not wav_path.is_absolute():
            wav_path = resolve_fixture(args.wav)
        pcm16, frames = read_wav_pcm16(wav_path)
        result = run_stream(
            args.host, args.port, args.model, pcm16, frames,
            chunk_frames=args.chunk_frames, realtime=args.realtime,
            timeout=args.timeout, open_only=args.open_only)
        statistics = (result.get("completed") or {}).get("statistics", {})
        output = {
            "transcript": result["transcript"],
            "input_frames": frames,
            "audio_ms": round(frames / 16000.0 * 1000.0, 3),
            "chunk_frames": args.chunk_frames,
            "realtime": args.realtime,
            "timings_ms": result["timings_ms"],
            "statistics": statistics,
            "terminal": result["terminal"],
            "error": result["error"],
            "limits": result["limits"],
            "events": result["events"],
        }
        service_ms = statistics.get("service_ms")
        if service_ms:
            audio_ms = frames / 16000.0 * 1000.0
            output["rtf_service"] = round(service_ms / audio_ms, 4) if audio_ms else 0.0
        print(json.dumps(output, indent=2, sort_keys=True))
        if args.json_out:
            Path(args.json_out).write_text(
                json.dumps(output, indent=2, sort_keys=True) + "\n")
        return 0
    raise SystemExit("select --suite or --measure")


if __name__ == "__main__":
    raise SystemExit(main())
