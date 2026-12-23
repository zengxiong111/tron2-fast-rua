"""Ask a local Fast-RUA-4B-SFT GGUF for one TRON2 action. Never execute it.

Run with --weights DIR --image RGB.png --out decision.json. Requires a
llama-server build with vision, Jinja and Unix sockets, e.g. build 12977.
The image, raw model answer and instruction are bound in one audit record.
"""

import argparse
import base64
import hashlib
import http.client
import json
import re
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from .env import INSTRUCTION, InvalidAction, check_action

MODEL = "Fast-RUA-4B-SFT"
FILES = (f"{MODEL}-Q8_0.gguf", f"mmproj-{MODEL}-F16.gguf", "chat_template.jinja")
SYSTEM = (
    "You control a simulated TRON2 robot. Use the camera image and task to choose one action. "
    "The left gripper starts open. It can stay open (close=0) or close (close=1) before a fixed upward "
    "movement (lift=1). The right arm stays still. Return only a JSON object containing the key "
    "'left' with two integer fields 'close' and 'lift'. No other fields, text or code."
)


def unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise InvalidAction("duplicate JSON key")
    return result


def parse_action(raw):
    """Only a complete response representing one valid macro can be accepted."""
    if not isinstance(raw, str) or len(raw) > 2048:
        raise InvalidAction("invalid response length or type")
    raw = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", raw, flags=re.S)
    try:
        action = json.loads(fence.group(1) if fence else raw, object_pairs_hook=unique_object)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise InvalidAction("expected one complete JSON action") from exc
    check_action(action)
    return action


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def request_payload(data, instruction):
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    else:
        raise ValueError("expected PNG or JPEG")
    if not instruction.strip() or len(instruction) > 1000:
        raise ValueError("expected a task instruction of 1 to 1000 characters")
    uri = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
    return {
        "model": MODEL,
        "temperature": 0,
        "seed": 0,
        "max_tokens": 96,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": uri}},
                    {"type": "text", "text": instruction},
                ],
            },
        ],
    }


class LocalConnection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.path))


def request(path, payload=None):
    conn = LocalConnection(path, 1 if payload is None else 120)
    try:
        if payload is None:
            conn.request("GET", "/health")
        else:
            conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        body = response.read(256 * 1024)
        if response.status != 200:
            raise RuntimeError(f"llama-server returned HTTP {response.status}")
        return json.loads(body)
    finally:
        conn.close()


def infer(weights, payload, server="llama-server"):
    model, projection, template = [weights / f for f in FILES]
    with tempfile.TemporaryDirectory(prefix="rua-", dir="/tmp") as temp:
        path = Path(temp) / "infer.sock"
        command = [
            server,
            "--offline",
            "--host",
            str(path),
            "--no-webui",
            "--alias",
            MODEL,
            "--model",
            str(model),
            "--mmproj",
            str(projection),
            "--chat-template-file",
            str(template),
            "--threads",
            "4",
            "--ctx-size",
            "4096",
            "--parallel",
            "1",
            "--reasoning",
            "off",
            "--no-warmup",
            "--n-gpu-layers",
            "99",
            "--log-disable",
        ]
        start = time.monotonic()
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL)
        try:
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited with code {proc.returncode}")
                if time.monotonic() - start > 90:
                    raise TimeoutError("llama-server did not become ready")
                try:
                    if request(path).get("status") == "ok":
                        break
                except (OSError, RuntimeError):
                    pass
                time.sleep(0.1)
            ready = time.monotonic()
            reply = request(path, payload)
            return reply, {"startup_s": ready - start, "request_s": time.monotonic() - ready}
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def decision(reply):
    if reply.get("model") != MODEL or len(reply.get("choices", ())) != 1:
        raise ValueError("expected one reply from the requested model")
    choice = reply["choices"][0]
    raw = choice["message"].get("content")
    result = dict(raw_text=raw, finish_reason=choice.get("finish_reason"), usage=reply.get("usage"), action=None)
    try:
        if result["finish_reason"] != "stop" or choice["message"].get("tool_calls"):
            raise InvalidAction("incomplete answer or unexpected tool call")
        result.update(action=parse_action(raw), status="accepted")
    except InvalidAction as exc:
        result.update(status="rejected", error=str(exc))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--instruction", default=INSTRUCTION)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server", default="llama-server")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new output file")
    with args.image.open("rb") as handle:
        image = handle.read(16 * 1024 * 1024 + 1)
    if len(image) > 16 * 1024 * 1024:
        parser.error("image larger than 16 MiB")
    payload = request_payload(image, args.instruction)
    hashes = {name: digest(args.weights / name) for name in FILES}
    reply, timings = infer(args.weights, payload, args.server)
    record = dict(
        model=MODEL,
        weights_sha256=hashes,
        image_sha256=hashlib.sha256(image).hexdigest(),
        instruction=args.instruction,
        system_prompt=SYSTEM,
        timings=timings,
        **decision(reply),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"status": record["status"], "action": record["action"], "timings": timings}))
    if record["status"] != "accepted":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
