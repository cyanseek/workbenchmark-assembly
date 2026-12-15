"""Reconcile the public solver and evaluator files with the maintained MJ bridge.

This script is an administrative audit outside the policy process. It emits
only task identifiers, counts, content digests and compact status codes.
"""

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path

import yaml
from mj_bridge.benchmark_core import load_registry, normalize_product
from mj_bridge.product_geometry import audit_product, footprint
from mj_bridge.recorded_layout import validate_layout


def raw(file):
    return yaml.load(file.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def target(src, name, registry):
    """The translation in scripts/import_workbenchmark.py, separately for every tier."""
    product = normalize_product({"blocks": src["blocks"]}, name=name)
    vertices = [xy for b in product["blocks"] for xy in footprint(b, registry)]
    origin = [(min(p[i] for p in vertices) + max(p[i] for p in vertices)) * 0.5 for i in (0, 1)]
    origin.append(min(b["target"]["position"][2] for b in product["blocks"]))
    for block in product["blocks"]:
        block["target"]["position"] = [
            round(p - o, 10) for p, o in zip(block["target"]["position"], origin)
        ]
    return product


def initial(product, ref, registry):
    """Only the evaluator may call this function. No initial positions go to the policy."""
    poses = ref.get("initial_blocks")
    if not poses:
        return "missing-layout"
    if not all(
        len(b.get("pos", [])) == 3
        and math.isclose(float(b["pos"][2]), 0.0495, abs_tol=1e-8)
        and len(b.get("rotation", [])) == 3
        and all(float(x) == 0 for x in b["rotation"][:2])
        for b in poses
    ):
        return "pose-convention"
    start = normalize_product({"blocks": poses})

    def inventory(p):
        return {b["id"]: (b["type"], b["color"]) for b in p["blocks"]}

    if inventory(start) != inventory(product):
        return (
            "id-inventory"
            if Counter(inventory(start).values()) == Counter(inventory(product).values())
            else "parts"
        )
    product["initial_layout"] = dict(
        frame="world_tabletop",
        blocks=[
            dict(
                id=b["id"],
                position_xy_m=b["target"]["position"][:2],
                yaw_deg=b["target"]["yaw_deg"],
            )
            for b in start["blocks"]
        ],
    )
    try:
        validate_layout(product, registry)
    except ValueError as e:
        if "outside" in str(e):
            return "table-range"
        if "overlapping" in str(e):
            return "loose-overlap"
        return "layout-invalid"
    return "accepted"


def audit(root, dest):
    registry = load_registry()
    result = {}
    for tier in range(1, 5):
        facts = []
        locations = sorted((root / "benchmark_tasks" / f"tier{tier}").glob("task_*.yaml"))
        assert len(locations) == 100
        for f in locations:
            gt = root / "ground_truth" / f"tier{tier}" / f.name
            x = raw(f)
            assert set(x) == {"blocks"}
            info = dict(
                task=f.stem,
                goal_sha256=sha256(f.read_bytes()).hexdigest(),
                evaluation_sha256=sha256(gt.read_bytes()).hexdigest(),
                bricks=len(x["blocks"]),
            )
            y = raw(gt)
            info["targets_match"] = x["blocks"] == y["blocks"]
            try:
                product = target(x, f.stem, registry)
                geometry = audit_product(product)
                info["findings"] = sorted({s["code"] for s in geometry["issues"]})
                info["layout"] = initial(product, y, registry)
            except ValueError:
                info["layout"] = "unsupported-schema"
                info.setdefault("findings", ["unsupported-schema"])
            facts.append(info)
        result[tier] = facts
        print(
            tier,
            sum(f["bricks"] for f in facts),
            sum(f["targets_match"] for f in facts),
            sum(not f["findings"] for f in facts),
            dict(Counter(u for f in facts for u in f["findings"])),
            dict(Counter(f["layout"] for f in facts)),
            flush=True,
        )
    with dest.open("x") as f:
        json.dump(result, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    audit(a.root, a.dest)
