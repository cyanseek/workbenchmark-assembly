"""Offline cross-check of motion samples and final poses. No MuJoCo or policy import."""

import argparse
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml

from report import records, sha


def yaw_distance(angle, block):
    period = math.pi if block["type"] == "brick_4x2" else math.pi / 2
    return abs(math.remainder(angle - math.radians(float(block["rotation"][2])), period))


def pose_counts(snap, goals):
    literal = native = upright = 0
    for g, pose in zip(goals, snap["poses"], strict=True):
        x, y, z = pose["position"]
        w, i, j, k = pose["quaternion_wxyz"]
        assert abs(w * w + i * i + j * j + k * k - 1) < 1e-6
        good = 1 - 2 * (i * i + j * j) >= math.cos(math.radians(3))
        upright += int(good)
        a, b, c = g["pos"]
        g_xy = math.hypot(x - a, y - b) <= 0.001
        yaw = math.atan2(2 * (i * j + w * k), 1 - 2 * (j * j + k * k))
        g_yaw = yaw_distance(yaw, g) <= math.radians(8)
        if g_xy and g_yaw and good:
            literal += int(abs(z - (0.0586 + c)) <= 0.0004)
            native += int(abs(z - (0.0586 + round(c / 0.0191) * 0.0192)) <= 0.0004)
    assert (literal, native, upright) == (
        snap["literal_poses"],
        snap["native_poses"],
        snap["upright"],
    )


def examine(row, archive, dataset):
    target = dataset / "benchmark_tasks" / row["file"]
    assert sha(target) == row["target_sha256"]
    goals = yaml.load(target.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))[
        "blocks"
    ]
    for outcome in row["snapshots"]:
        pose_counts(outcome, goals)
    with np.load(archive, allow_pickle=False) as data:
        q = data["q"]
        assignment = data["assignment"]
        scene = str(data["xml"])
    assert sha256(q.tobytes()).hexdigest() == row["trajectory_sha256"]
    assert sha256(scene.encode()).hexdigest() == row["xml_sha256"]
    tree = ET.fromstring(scene)
    n = len(goals)
    assert tree.find("equality") is None and tree.find("tendon") is None
    assert len(tree.findall(".//freejoint")) == n
    assert len(tree.findall(".//actuator/position")) == 8
    assert sorted(assignment) == list(range(n)) and n == row["bricks"]
    m = row["motion"]
    stride = row["stride"]
    assert stride == 20 and q.shape == ((m["steps"] + stride - 1) // stride, n * 7 + 8)
    assert np.isfinite(q).all()
    pieces = q[:, : n * 7].reshape(len(q), n, 7)[:, assignment, :]
    assert np.allclose(np.linalg.norm(pieces[:, :, 3:], axis=2), 1, atol=1.0e-6, rtol=0)
    xyz = pieces[:, :, :3]
    arm = q[:, -8:]
    assert np.all(arm[:, :3] >= [-0.238, -0.5, 0]) and np.all(arm[:, :3] <= [0.762, 0.5, 2.0])
    speeds = np.linalg.norm(np.diff(xyz, axis=0), axis=-1) * 100.0
    horizontal = vertical = 0.0
    transfers = Counter()
    prev = 0
    for j, phase, lo, hi in row["stages"]:
        assert prev == lo < hi
        prev = hi
        if phase not in ("lift", "carry", "lower full"):
            continue
        s = slice((lo + stride - 1) // stride, (hi + stride - 1) // stride)
        offset = xyz[s, j] - arm[s, :3]
        transfers[j] += 1
        horizontal = max(horizontal, float(np.linalg.norm(offset[:, :2], axis=1).max()))
        vertical = max(vertical, float(np.max(np.abs(offset[:, 2] + 0.0046))))
    assert transfers == Counter({i: 3 for i in range(n)})
    err = 0.0
    for j, snap in enumerate(row["snapshots"]):
        sample = (m["steps"] - (1 - j) * 1000 - 1) // stride
        terminal = np.array([p["position"] for p in snap["poses"]])
        err = max(err, float(np.max(np.linalg.norm(xyz[sample] - terminal, axis=1))))
    settle = xyz[-50:]
    drift = float(np.max(np.linalg.norm(settle - settle[0], axis=2)))
    peak = float(speeds.max())
    # These extra checks catch teleportation or a claimed success without
    # transport. They have no role in the recorded metric.
    flagged = bool(row["success"] and (max(horizontal, vertical, err, drift) > 0.001 or peak > 1.6))
    return dict(
        case=row["case"],
        frames=len(q),
        parts=n,
        peak_m_s=peak,
        transfer_xy_mm=horizontal * 1000,
        transfer_z_mm=vertical * 1000,
        end_gap_mm=err * 1000,
        drift_mm=drift * 1000,
        flagged=flagged,
        trajectory_sha256=row["trajectory_sha256"],
        sha256=sha(archive),
    )


def check(root, dataset, out):
    items = []
    errors = []
    for row in records(root):
        path = root / "replays" / (row["case"] + ".npz")
        if "error_type" in row:
            errors.append(row["case"])
        else:
            items.append(examine(row, path, dataset))
    assert len(items) + len(errors) == 400
    maxima = {
        k: max((v[k] for v in items), default=0)
        for k in ("peak_m_s", "transfer_xy_mm", "transfer_z_mm", "end_gap_mm", "drift_mm")
    }
    report = dict(
        checked=len(items),
        errors=errors,
        frames=sum(v["frames"] for v in items),
        flagged=[v["case"] for v in items if v["flagged"]],
        maxima=maxima,
    )
    print(json.dumps(report, indent=1))
    with out.open("x", encoding="utf8") as f:
        json.dump(dict(report=report, items=items), f, indent=1, allow_nan=False)
        f.write("\n")
    if report["flagged"]:
        raise AssertionError("inspect flagged successes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("dataset", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    check(a.run, a.dataset, a.out)
