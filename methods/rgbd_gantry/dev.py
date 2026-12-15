"""Developer fixtures fabricated separately from the 400 evaluation layouts."""

from mj_bridge.benchmark_core import normalize_product


def fixture(name):
    candidates = {
        "stack": [(4, 0, 0, 0, 0), (4, 0, 0, 1, 90)],
        "arch": [(2, -2, 0, 0, 0), (2, 2, 0, 0, 0), (4, 0, 0, 1, 0)],
        "corner": [
            (4, -1, -1, 0, 90),
            (4, 1, -1, 0, 90),
            (4, 0, -2, 1, 0),
            (4, 0, 0, 1, 0),
            (2, 0, 0, 2, 90),
        ],
        "tower": [(4, 0, 0, 0, 0), (4, 0, 0, 1, 90), (2, 0, 0, 2, 0), (2, 0, 0, 3, 0)],
        "overhang": [(2, 0, 0, 0, 0), (4, 1, 0, 1, 0), (4, 1, 0, 2, 0), (2, 0, 0, 3, 0)],
    }
    # Three alternating layers of four long parts. Vary the supply
    # orientation and put repeated colours in the same image.
    candidates["walls"] = (
        [(4, 0, y, 0, 0) for y in (-3, -1, 1, 3)]
        + [(4, x, y, 1, 90) for x in (-1, 1) for y in (-2, 2)]
        + [(4, 0, y, 2, 0) for y in (-2, 0, 2)]
        + [(4, 0, 0, 3, 90)]
    )
    # Negative controls. The four towers and two outriggers are intentionally disconnected.
    candidates["cells"] = [(2, x, y, z, 0) for z in range(3) for x in (-1, 1) for y in (-1, 1)]
    candidates["stair"] = [(4, x, y, 0, 0) for x in (-2, 2) for y in (-2, 0, 2)] + [
        (4, -1, -1, 1, 90),
        (4, 1, 1, 1, 90),
        (4, 0, 0, 2, 0),
        (2, 0, 0, 3, 0),
    ]
    src = []
    goal = []
    for i, (size, x, y, z, theta) in enumerate(candidates[name]):
        raw = dict(
            name=f"b{i}", type=f"brick_{size}x2", color=["green", "blue", "red", "yellow"][i % 4]
        )
        goal.append(
            dict(raw, pos=[x * 0.016, 0.148 + y * 0.016, z * 0.0191], rotation=[0, 0, theta])
        )
        if name in ("walls", "cells", "stair"):
            src.append(
                dict(
                    raw,
                    pos=[0.1367 + i % 4 * 0.1497, -0.12545 - 0.1094 * (i // 4), 0.0495],
                    rotation=[0, 0, (7 * i + 3) % 41 - 20],
                )
            )
        else:
            src.append(
                dict(raw, pos=[0.198 + i * 0.084, -0.18 - 0.028 * i, 0.0495], rotation=[0, 0, 0])
            )
    return normalize_product(dict(blocks=src))["blocks"], goal
