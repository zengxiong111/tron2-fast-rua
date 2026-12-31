"""Local Fast-RUA loop for simulator calls on hosts without Linux worker confinement.

Interpret a small Python subset, never exec/eval a model reply. Only explicitly
registered simulator methods can have side effects. The caller supplies fresh
pixels, control checks, command budgets and final task verification.
"""

import ast
import base64
import json
import operator
import re
from dataclasses import is_dataclass
from pathlib import Path

import cv2
import numpy as np

_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_ALLOWED = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.Name,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Load,
    ast.Store,
    ast.Call,
    ast.Attribute,
    ast.keyword,
    ast.Subscript,
    ast.BinOp,
    ast.UnaryOp,
    ast.USub,
    ast.UAdd,
    ast.If,
    ast.Compare,
    ast.Not,
    *_ARITHMETIC,
    *_COMPARE,
)


def _number(value):
    if type(value) not in (float, int) or not (-1e12 <= value <= 1e12):
        raise ValueError("expected finite bounded number")
    return value


def _plain(value):
    """Copy the data boundary, expanding status properties used by the deployment API."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray) and value.size <= 4096:
        return value.tolist()
    if is_dataclass(value) and not isinstance(value, type):
        fields = {k: v for k, v in vars(value).items() if not k.startswith("_")}
        if "arms" in fields:
            fields.update(fields["arms"])
        if "feedback" in fields:
            fields.update(fields.pop("feedback"))
        if hasattr(value, "ok"):
            fields["ok"] = value.ok
        return fields
    raise TypeError("expected plain robot data")


def _copy(value):
    # Stream the length check so nested references cannot expand exponentially.
    chunks = []
    size = 0
    for chunk in json.JSONEncoder(default=_plain, allow_nan=False).iterencode(value):
        size += len(chunk)
        if size > 32768:
            raise ValueError("value too large")
        chunks.append(chunk)
    return json.loads("".join(chunks))


def _method(node):
    path = []
    while isinstance(node, ast.Attribute):
        path.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id != "robot" or not path:
        raise ValueError("only explicit robot methods are callable")
    return ".".join(reversed(path))


def _validate(code, methods, max_calls):
    if len(code) > 4096:
        raise ValueError("cell too long")
    tree = ast.parse(code)
    if not tree.body:
        raise ValueError("empty cell")
    calls = 0
    for count, node in enumerate(ast.walk(tree)):
        if count >= 256 or not isinstance(node, _ALLOWED):
            raise ValueError(f"unsupported or oversized cell at {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("private name")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("private field")
        if isinstance(node, ast.Assign):
            if (
                len(node.targets) != 1
                or not isinstance(node.targets[0], ast.Name)
                or node.targets[0].id in ("robot", "print")
            ):
                raise ValueError("assign to a variable only")
        if isinstance(node, ast.Call):
            keys = [x.arg for x in node.keywords]
            if any(not k or k.startswith("_") for k in keys) or len(keys) != len(set(keys)):
                raise ValueError("invalid keywords")
            if isinstance(node.func, ast.Name) and node.func.id == "print" and not keys:
                continue
            method = _method(node.func)
            if method not in methods:
                raise ValueError(f"unknown robot method: {method}")
            calls += 1
            if calls > max_calls:
                raise ValueError("cell exceeds robot call limit")
        if isinstance(node, ast.Constant) and node.value is not None and type(node.value) not in (str, bool):
            _number(node.value)
        if isinstance(node, ast.Dict) and not all(
            isinstance(k, ast.Constant) and isinstance(k.value, str) for k in node.keys
        ):
            raise ValueError("dictionary keys must be literal strings")
    return tree


class PythonLoop:
    """One visual observation per step. Variables persist as plain data."""

    def __init__(self, client, model, folder, methods, *, max_calls=8):
        self.client, self.model = client, model
        self.folder = Path(folder)
        (self.folder / "pictures").mkdir(exist_ok=True, parents=True)
        self.methods = dict(methods)
        self.max_calls = max_calls
        self.variables = {}
        self.rows = []

    def _save(self):
        tmp = self.folder / "python.json.tmp"
        tmp.write_text(json.dumps(self.rows, ensure_ascii=True, allow_nan=False, indent=2))
        tmp.replace(self.folder / "python.json")

    def _execute(self, row):
        tree = _validate(row["code"], self.methods, self.max_calls)
        output = []

        def evaluate(node):
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):
                return self.variables[node.id]
            if isinstance(node, (ast.List, ast.Tuple)):
                return _copy([evaluate(x) for x in node.elts])
            if isinstance(node, ast.Dict):
                return _copy({k.value: evaluate(v) for k, v in zip(node.keys, node.values)})
            if isinstance(node, ast.Attribute):
                obj = evaluate(node.value)
                if not isinstance(obj, dict):
                    raise ValueError("expected robot data field")
                return obj[node.attr]
            if isinstance(node, ast.Subscript):
                obj, key = evaluate(node.value), evaluate(node.slice)
                if type(key) not in (int, str):
                    raise ValueError("invalid index")
                return obj[key]
            if isinstance(node, ast.BinOp):
                left, right = _number(evaluate(node.left)), _number(evaluate(node.right))
                return _number(_ARITHMETIC[type(node.op)](left, right))
            if isinstance(node, ast.UnaryOp):
                item = evaluate(node.operand)
                if isinstance(node.op, ast.Not):
                    return not item
                return -_number(item) if isinstance(node.op, ast.USub) else _number(item)
            if isinstance(node, ast.Compare):
                left = evaluate(node.left)
                for op, expr in zip(node.ops, node.comparators):
                    right = evaluate(expr)
                    if not _COMPARE[type(op)](left, right):
                        return False
                    left = right
                return True
            if isinstance(node, ast.Call):
                args = [evaluate(a) for a in node.args]
                if isinstance(node.func, ast.Name):  # only print passed validation
                    output.append(" ".join(map(str, args))[:2048])
                    return None
                kwargs = {x.arg: evaluate(x.value) for x in node.keywords}
                method = _method(node.func)
                call = dict(method=method, args=_copy(args), kwargs=_copy(kwargs))
                row["calls"].append(call)
                self._save()
                value = self.methods[method](*_copy(args), **_copy(kwargs))
                call["result"] = _copy(value)
                self._save()
                return call["result"]
            raise ValueError("unsupported expression")

        def statements(body):
            for stmt in body:
                if isinstance(stmt, ast.Assign):
                    key = stmt.targets[0].id
                    if key not in self.variables and len(self.variables) >= 128:
                        raise ValueError("variable limit")
                    self.variables[key] = _copy(evaluate(stmt.value))
                elif isinstance(stmt, ast.If):
                    statements(stmt.body if evaluate(stmt.test) else stmt.orelse)
                else:
                    result = evaluate(stmt.value)
                    if result is not None:
                        output.append(str(result)[:2048])

        statements(tree.body)
        row["output"] = "\n".join(output)[-4096:]

    def step(self, prompt, rgb, *, grammar=None, max_tokens=256, system=None):
        """Run one model-authored cell. Record rejected cells without retrying motion."""
        if self.rows:
            previous = self.rows[-1]
            feedback = previous["error"] or previous["output"] or str(previous["calls"])[-1000:]
            prompt += f"\nPrevious Python cell:\n{previous['code']}\nFeedback: {feedback[:1500]}\nNext Python cell:"
        images = [rgb] if isinstance(rgb, np.ndarray) else list(rgb)
        if not 1 <= len(images) <= 3:
            raise ValueError("expected one to three RGB images")
        content, paths = [], []
        for index, frame in enumerate(images):
            path = f"pictures/python-{len(self.rows):03d}-{index}.png"
            png = cv2.imencode(".png", frame[:, :, ::-1])[1].tobytes()
            (self.folder / path).write_bytes(png)
            paths.append(path)
            uri = "data:image/png;base64," + base64.b64encode(png).decode()
            content.append(dict(type="image_url", image_url=dict(url=uri)))
        content.append(dict(type="text", text=prompt))
        messages = [dict(role="user", content=content)]
        if system:
            messages.insert(0, dict(role="system", content=system))
        params = dict(
            model=self.model,
            temperature=0,
            seed=0,
            max_tokens=max_tokens,
            chat_template_kwargs=dict(enable_thinking=False),
        )
        if grammar is not None:
            params["grammar"] = grammar
        row = dict(
            prompt=prompt,
            system=system,
            image=paths[0],
            images=paths,
            params=params,
            code="",
            calls=[],
            output="",
            error=None,
        )
        self.rows.append(row)
        self._save()
        try:
            response = self.client.post("chat/completions", timeout=90, json=dict(**params, messages=messages))
            row["response"] = response.raise_for_status().json()
            choice = row["response"]["choices"][0]
            text = choice["message"]["content"].strip()
            block = re.fullmatch(r"```(?:python|py)?\s*(.*?)\s*```", text, re.S)
            row["code"] = block[1] if block else text
            if choice.get("finish_reason") == "length":
                raise ValueError("model cell truncated")
            self._execute(row)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        finally:
            self._save()
        return row
