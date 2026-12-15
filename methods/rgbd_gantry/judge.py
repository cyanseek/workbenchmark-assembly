"""Evaluation-only measurements for free-standing, contact-based assembly.

The controller never receives the association, motion, contact or score data.
All poses are evaluated on the physical bodies associated *before* execution.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from mj_bridge.benchmark_core import score_episode
from mj_bridge.scene_builder import COLLISION_Z_OFFSET
from scipy.optimize import linear_sum_assignment

from calibration import TOP, H


def match(initial, goals, plan):
    """Targets specify shape and colour. Lock source identity by the initial
    camera estimate, before the robot starts. No final-state matching.
    """
    n = len(goals)
    if n != len(plan) or set(r[0] for r in plan) != set(range(n)):
        raise ValueError("incomplete operation list")
    distances = np.full((n, len(initial)), 10.0)
    for i, estimate, _ in plan:
        for k, b in enumerate(initial):
            if (goals[i]["type"], goals[i]["color"]) != (estimate.kind, estimate.color):
                raise ValueError("detection inconsistent with task")
            if (b["type"], b["color"]) != (estimate.kind, estimate.color):
                continue
            distances[i, k] = np.linalg.norm(np.asarray(estimate.xy) - b["target"]["position"][:2])
    a, b = linear_sum_assignment(distances)
    if len(a) != n or max(distances[a, b]) > 0.001:
        raise ValueError("no one-to-one sensing match")
    return b.tolist(), float(max(distances[a, b]))


def bodies(m, indices):
    return [int(m.body("part" + str(k)).id) for k in indices]


def half_extent(g):
    size = [0.032 if g["type"] == "brick_4x2" else 0.016, 0.016]
    return size[::-1] if round(g["rotation"][2] / 90) % 2 else size


def requested(goals):
    edges = []
    ground = set()
    height = [int(round(g["pos"][2] / 0.0191)) for g in goals]
    for j, x in enumerate(goals):
        if height[j] == 0:
            ground.add(j)
        for i, y in enumerate(goals):
            if height[j] != height[i] + 1:
                continue
            if all(
                abs(x["pos"][k] - y["pos"][k]) < half_extent(x)[k] + half_extent(y)[k] - 1e-8
                for k in (0, 1)
            ):
                edges.append((i, j))
        if j not in ground and not any(b == j for a, b in edges):
            raise ValueError("target without support")
    return edges, ground, height


def forces(m, d, ids):
    plate = int(m.body("assembly").id)
    part_set = set(ids)
    seen = set()
    upward = {}
    jaw = int(m.body("X").id)
    robot_touch = False
    buf = np.zeros(6)
    for k, c in enumerate(d.contact):
        a, b = (int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2]))
        if a not in part_set and b not in part_set:
            continue
        if a >= jaw or b >= jaw:
            robot_touch = True
        if (a not in part_set and a != plate) or (b not in part_set and b != plate):
            continue
        mujoco.mj_contactForce(m, d, k, buf)
        if buf[0] <= 1.0e-8:
            continue
        f = (c.frame.reshape(3, 3).T @ buf[:3])[2]
        seen.add((a, b))
        seen.add((b, a))
        upward[a, b] = upward.get((a, b), 0.0) + float(f)
        upward[b, a] = upward.get((b, a), 0.0) - float(f)
    return seen, upward, robot_touch, plate


def pose(m, d, k):
    q = d.xquat[k].copy()
    w, x, y, z = q
    return dict(
        position=d.xpos[k].copy().tolist(),
        yaw_rad=math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        quaternion_wxyz=q.tolist(),
    )


def main_component(nodes, links):
    graph = {k: set() for k in nodes}
    for a, b in links:
        if a in graph and b in graph:
            graph[a].add(b)
            graph[b].add(a)
    best = set()
    while graph:
        start = min(graph)
        todo = {start}
        group = set()
        while todo:
            x = todo.pop()
            if x not in graph:
                continue
            todo.update(graph.pop(x))
            group.add(x)
        if len(group) > len(best):
            best = group
    return best


def measure(m, d, goals, ids, window):
    """Sample exact poses and touching pairs at one settlement check.

    Estimate load from impulse over the preceding 50 ms. Instantaneous
    contact forces oscillate even on stationary stacks.
    """
    assert all(bool(d.body_awake[k]) for k in ids)
    obs = [pose(m, d, i) for i in ids]
    edges, ground, h = requested(goals)
    seen, instant, touch, plate = forces(m, d, ids)
    assert window
    lift = {p: sum(x.get(p, 0.0) for x in window) / len(window) for p in set().union(*window)}
    support_ratio = []
    instant_ratio = []
    # The product uses the original 19.1 mm offsets. Also score the
    # simulation's manufactured layer pitch of 19.2 mm for diagnosis.
    # Both calls use the unmodified upstream plastic-contact scorer.
    base = TOP + H / 2 - COLLISION_Z_OFFSET

    def evaluate(physical):
        items = [
            dict(
                id=str(i),
                type=g["type"],
                position=[g["pos"][0], g["pos"][1], base + (H * h[i] if physical else g["pos"][2])],
                yaw_rad=math.radians(g["rotation"][2]),
            )
            for i, g in enumerate(goals)
        ]
        fact = {str(i): b for i, b in enumerate(obs)}
        return score_episode(dict(target_blocks=items, contact_profile="plastic"), fact)

    literal = evaluate(False)
    manufactured = evaluate(True)
    held = []
    for j, body in enumerate(ids):
        lower = [plate] if j in ground else [ids[a] for a, b in edges if b == j]
        load = sum(lift.get((k, body), 0.0) for k in lower)
        close = abs(obs[j]["position"][2] - base - h[j] * H) < 0.0004
        weight = m.body_mass[body] * 9.81
        support_ratio.append(float(load / weight))
        instant_ratio.append(float(sum(instant.get((k, body), 0.0) for k in lower) / weight))
        held.append(bool(close and load >= 0.8 * weight and any((k, body) in seen for k in lower)))
    connected = []
    accurate = []
    for i, j in edges:
        if (ids[i], ids[j]) not in seen:
            continue
        connected.append((i, j))
        a, b = obs[i], obs[j]
        dt = np.subtract(b["position"], a["position"]) - np.subtract(
            goals[j]["pos"], goals[i]["pos"]
        )
        relative_yaw = (b["yaw_rad"] - a["yaw_rad"]) - math.radians(
            goals[j]["rotation"][2] - goals[i]["rotation"][2]
        )
        sym = math.pi if goals[i]["type"] == goals[j]["type"] == "brick_4x2" else math.pi / 2
        yaw = abs(math.remainder(relative_yaw, sym))
        seated = held[i] and held[j]
        axes = all(manufactured["blocks"][k]["upright"] for k in (i, j))
        if (
            seated
            and axes
            and np.linalg.norm(dt[:2]) <= 0.001
            and abs(dt[2]) <= 0.0004
            and yaw <= math.radians(8)
        ):
            accurate.append((i, j))
    present = {
        i
        for i, b in enumerate(obs)
        if abs(b["position"][0]) <= 0.192
        and abs(b["position"][1] - 0.148) <= 0.192
        and b["position"][2] > TOP
    }
    main = main_component(present, connected)
    stable = len(main) == len(ids) and all(held)
    violation = 1 - len(main) / len(present) if present else 1.0
    raw_win = bool(literal["success"] and stable and not touch)
    return dict(
        success=raw_win,
        physical_success=bool(manufactured["success"] and stable and not touch),
        literal_poses=literal["placed"],
        native_poses=manufactured["placed"],
        poses=obs,
        edges=len(edges),
        contacts=len(connected),
        accurate=len(accurate),
        contact_pairs=connected,
        accurate_pairs=accurate,
        seated=sum(held),
        anchored=stable,
        robot_touch=touch,
        support_ratio=support_ratio,
        instant_ratio=instant_ratio,
        upright=sum(x["upright"] for x in literal["blocks"]),
        peak_residual_speed=float(np.max(np.abs(d.qvel[:-8]))),
        main_component=len(main),
        present=len(present),
        stability_violation=violation,
        worst_xy_mm=1000 * max(x["xy_error_m"] for x in literal["blocks"]),
        worst_z_mm=1000 * max(x["z_error_m"] for x in literal["blocks"]),
        worst_native_z_mm=1000 * max(x["z_error_m"] for x in manufactured["blocks"]),
        worst_yaw_deg=max(x["yaw_error_deg"] for x in literal["blocks"]),
    )


def score(start, end, motion):
    # Joint requirements on the same run. A connection counts toward
    # accuracy only if it is measured at both settlement checks.
    ok = (
        motion["released"]
        and motion["held"]
        and motion["max_penetration_mm"] <= 0.5
        and motion["clear_settlement"]
    )
    accurate = len(set(start["accurate_pairs"]) & set(end["accurate_pairs"]))
    n = end["edges"]
    assert n == start["edges"] and n > 0
    return dict(
        success=bool(ok and start["success"] and end["success"]),
        physical_success=bool(ok and start["physical_success"] and end["physical_success"]),
        execution_accuracy=accurate / n,
        correct_connections=accurate,
        connections=n,
        stability_violation=end["stability_violation"],
        safety_checks=bool(ok),
    )
