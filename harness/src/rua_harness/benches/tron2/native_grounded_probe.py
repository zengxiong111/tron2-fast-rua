"""Compare the same single sentence before and after archived, unmodified views.

Only the local model endpoint is used. There is no motor connection and this
probe never reads the physics trace. Use the independent USD audit for scoring.
"""

import argparse
from pathlib import Path

import httpx

from .native_grounded import dump, parse_plan, query, sha
from .native_grounded_audit import exposure


def compare(client, root, indices, model, seed=42):
    records = []
    points = []
    for index in indices:
        row, _, images, _ = exposure(root, index)
        for first in (False, True):
            body = query(model, images, seed)
            if not first:
                parts = body["messages"][0]["content"]
                parts.append(parts.pop(0))
            response = client.post("chat/completions", json=body, timeout=180)
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            record = dict(
                frame=index,
                step_id=row["step_id"],
                task_first=first,
                request_sha256=sha(response.request.content),
                input_sha256=[sha(b) for b in images],
                model=data["model"],
                prompt_tokens=data["usage"]["prompt_tokens"],
                answer=choice["message"]["content"],
            )
            records.append(record)
            try:
                if choice["finish_reason"] != "stop" or not isinstance(record["answer"], str):
                    raise ValueError("incomplete response")
                point, _ = parse_plan(record["answer"])
            except ValueError as exc:
                record["reject"] = str(exc)
                continue
            points.append(dict(frame=index, camera=point["camera"], norm1000=[point["x1000"], point["y1000"]]))
            record["point_index"] = len(points) - 1
    return records, points


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--frames", nargs="+", type=int, required=True)
    p.add_argument("--model", default="Fast-RUA-4B-SFT")
    p.add_argument("--endpoint", default="http://127.0.0.1:18187/v1")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if min(args.frames) < 0 or args.out.exists():
        p.error("use nonnegative exposure indices and a fresh directory")
    with httpx.Client(base_url=args.endpoint, trust_env=False) as client:
        records, points = compare(client, args.root, args.frames, args.model)
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "pairs.json", records)
    dump(args.out / "points.json", points)


if __name__ == "__main__":
    main()
