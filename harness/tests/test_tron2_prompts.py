"""Check the TRON2 prompt against the sandbox proxy without a simulator or model."""

import ast
import inspect
import re
import unittest
from unittest.mock import Mock

from rua_harness.benches.tron2.proxy import Robot
from rua_harness.robot.results import Grip
from rua_harness.runtime.card import system_prompt


class Tron2PromptTests(unittest.TestCase):
    def test_six_chapters(self):
        prompt = system_prompt("tron2")
        self.assertEqual(re.findall(r"^# (\d+)\.", prompt, re.MULTILINE), list("123456"))
        for term in ("base_Link", "30 mm", "contact=True", "mesh_gap_m", "no automatic evaluator"):
            self.assertIn(term, prompt)

    def test_dynamic_chapters(self):
        prompt = system_prompt("tron2", variant="dynamic")
        self.assertEqual(re.findall(r"^# (\d+)\.", prompt, re.MULTILINE), list("123456"))
        for term in ("base_Link", "30 mm", "contact=True", "contacts", "60 mm", "0.5 s", "motor torque"):
            self.assertIn(term, prompt)
        for stale in ("kinematics only", "blocks are fixed", "no automatic evaluator", "without simulating"):
            self.assertNotIn(stale, prompt)

    def test_examples_match_proxy(self):
        for variant in (None, "dynamic"):
            with self.subTest(variant=variant):
                self._check_examples(system_prompt("tron2", variant=variant))

    def _check_examples(self, prompt):
        # Bind expressions as syntax trees so names such as xyz can stand for
        # measurements. Never execute code from a prompt in the host process.
        snippets = re.findall(r"```python\n(.*?)```", prompt, re.DOTALL)
        self.assertTrue(snippets)
        examples = re.findall(r"`([^`\n]*robot\.[^`\n]*)`", prompt)
        seen = set()
        for code in snippets + examples:
            with self.subTest(code=code):
                for node in ast.walk(ast.parse(code)):
                    match node:
                        case ast.Attribute(value=ast.Name(id="robot"), attr=name):
                            self.assertTrue(hasattr(Robot, name))
                            seen.add(name)
                        case ast.Call(func=ast.Attribute(value=ast.Name(id="robot"), attr=name)):
                            signature = inspect.signature(getattr(Robot, name))
                            signature.bind(None, *node.args, **{k.arg: k.value for k in node.keywords})
        self.assertEqual(seen, {name for name in dir(Robot) if not name.startswith("_")})

    def test_gripper_settings_are_independent_per_call(self):
        dispatch = Mock(return_value=Grip("right", opening=0.5, width_m=0.0425, holding=None))
        robot = Robot(dispatch)
        grip = robot.gripper("right", 0.5, speed=40, force=70)
        dispatch.assert_called_with("gripper", ("right", 0.5), {"speed": 40, "force": 70})
        self.assertIsNone(grip.holding)
        self.assertIn("unverified", str(grip))
        robot.gripper("right", "close")
        dispatch.assert_called_with("gripper", ("right", "close"), {"speed": 50, "force": 50})
        with self.assertRaises(TypeError):
            robot.gripper("right", "open", 50, 50)

    def test_six_chapter_signatures_against_deployment(self):
        """Read the sibling checkout as text, without importing its SDK or shadowing this package."""
        import os
        from pathlib import Path

        sibling = Path(__file__).resolve().parents[3] / "Fast-RUA-TRON2"
        root = Path(os.environ.get("TRON2_DEPLOY_ROOT", sibling))
        if "TRON2_DEPLOY_ROOT" not in os.environ and not root.is_dir():
            self.skipTest("set TRON2_DEPLOY_ROOT to the deployment checkout")

        def interface(source):
            cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "Robot")
            return {
                n.name: (ast.unparse(n.args), any(ast.unparse(d) == "property" for d in n.decorator_list))
                for n in cls.body
                if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
            }

        deployed = {}
        for file in ("robot/proxy.py", "real/tron2/tron2_proxy.py", "real/tron2/chapter_proxy.py"):
            deployed.update(interface((root / "harness/src/rua_harness" / file).read_text()))
        simulated = {}
        for cls in reversed(Robot.__mro__[:-1]):
            simulated.update(interface(inspect.getsource(cls)))
        self.assertEqual(simulated, deployed)
