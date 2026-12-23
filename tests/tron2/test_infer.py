"""No Kit, image decoder, model weights or network required."""

import base64
import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fast_rua.envs.tron2 import infer

CLOSE = {"left": {"close": 1, "lift": 1}}
OPEN = {"left": {"close": 0, "lift": 1}}


def response(text, finish="stop"):
    return {"model": infer.MODEL, "choices": [{"finish_reason": finish, "message": {"content": text}}]}


class InferenceTests(unittest.TestCase):
    def test_both_actions_pass_without_rewriting(self):
        for action in (CLOSE, OPEN):
            raw = json.dumps(action)
            for text in (raw, f"```json\n{raw}\n```"):
                result = infer.decision(response(text))
                self.assertEqual(result["status"], "accepted")
                self.assertEqual(result["action"], action)
                self.assertEqual(result["raw_text"], text)

    def test_malformed_combined_or_incomplete_do_not_produce_actions(self):
        raw = json.dumps(CLOSE)
        for text in (
            "",
            raw * 2,
            "Here is " + raw,
            raw + " extra",
            None,
            '{"left":{"close":1,"close":0,"lift":1}}',
            '{"left":{"close":true,"lift":1}}',
            '{"left":{"close":0,"lift":0}}',
            '{"left":{"close":Infinity,"lift":1}}',
            '{"left":{"close":1,"lift":1},"right":{}}',
        ):
            record = infer.decision(response(text))
            self.assertEqual(record["status"], "rejected")
            self.assertIsNone(record["action"])
            self.assertEqual(record["raw_text"], text)
        self.assertIsNone(infer.decision(response(raw, "length"))["action"])

    def test_request_sends_image_and_instruction(self):
        for image in (b"\xff\xd8\xffjpeg", b"\x89PNG\r\n\x1a\npng"):
            payload = infer.request_payload(image, "Leave this object still.")
            data, task = payload["messages"][1]["content"]
            self.assertEqual(base64.b64decode(data["image_url"]["url"].split(",", 1)[1]), image)
            self.assertEqual(task["text"], "Leave this object still.")
        with self.assertRaises(ValueError):
            infer.request_payload(b"invalid", "Pick it up.")

    def test_rejected_reply_is_saved_with_hashes_without_paths(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            out = path / "result.json"
            image = path / "test.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\npng")
            for file in infer.FILES:
                (path / file).write_bytes(file.encode())
            args = ["infer", "--image", str(image), "--weights", tmp, "--out", str(out)]
            with (
                patch("sys.argv", args),
                patch.object(infer, "infer", return_value=(response("bad"), {})),
                patch("builtins.print"),
                self.assertRaises(SystemExit),
            ):
                infer.main()
            record = json.loads(out.read_text())
            self.assertNotIn(tmp, out.read_text())
            self.assertIsNone(record["action"])
            self.assertEqual(record["raw_text"], "bad")
            self.assertEqual(record["image_sha256"], sha256(image.read_bytes()).hexdigest())
            self.assertEqual(record["weights_sha256"], {f: sha256(f.encode()).hexdigest() for f in infer.FILES})
