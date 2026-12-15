"""RGB-D perception, assembly order and joint commands. No simulator imports."""

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from calibration import BIAS, CLOSE, DT, GAINS, HOME, OPEN, PITCH, STUD, TOP, H


@dataclass(frozen=True)
class Part:
    kind: str
    color: str
    xy: tuple
    yaw: float


def wrap(angle, period):
    return (angle + 0.5 * period) % period - 0.5 * period


def sense(rgb, depth, K, T):
    """Fit the stud pattern from depth components in a calibrated overhead frame."""
    assert depth.shape == rgb.shape[:2] and rgb.shape[-1] == 3
    assert np.allclose(T[:3, 2], (0, 0, -1), atol=1e-5)
    height = T[2, 3] - depth
    live = (height > TOP + H - 0.0015) & (height < TOP + H + STUD + 0.0015)
    labels, n = ndimage.label(live, np.ones((3, 3)))
    objects = []
    for idx, crop in enumerate(ndimage.find_objects(labels), 1):
        component = labels[crop] == idx
        if component.sum() < 360:
            continue
        z = height[crop]
        top = component & (np.abs(z - (TOP + H + STUD)) < 0.0006)
        studs, s = ndimage.label(top, np.ones((3, 3)))
        centers = []
        for k, sl in enumerate(ndimage.find_objects(studs), 1):
            r, c = np.nonzero(studs[sl] == k)
            if len(c) < 42:
                continue
            row = crop[0].start + sl[0].start + r.mean() + 0.5
            col = crop[1].start + sl[1].start + c.mean() + 0.5
            q = np.linalg.solve(K, np.array([col, row, 1.0]))
            pts = T[:3, 3] + T[:3, :3] @ q * (T[2, 3] - TOP - H - STUD)
            centers.append(pts[:2])
        if len(centers) not in (4, 8):
            continue
        values = rgb[crop][component].mean(0)
        rv, gv, bv = values
        if rv > bv * 2 and gv > bv * 2 and min(rv, gv) > 0.48 * max(rv, gv):
            color = "yellow"
        else:
            color = ("red", "green", "blue")[int(np.argmax(values))]
        pts = np.array(centers)
        center = pts.mean(axis=0)
        a = pts - center
        v = a[:, 0] + 1j * a[:, 1]
        if len(v) == 4:
            angle = float(np.angle(-np.mean(v**4))) / 4
            kind = "brick_2x2"
        else:
            angle = float(np.angle(np.mean(v**2))) / 2
            kind = "brick_4x2"
        # Quantize only within measurement resolution of a cardinal axis.
        err = wrap(angle, math.pi / 2)
        if abs(err) < math.radians(0.24):
            angle -= err
        local = v * np.exp(-1j * angle)
        if np.max(np.abs(abs(local.imag) - PITCH * 0.5)) > 0.00038:
            continue
        want = [-0.5, 0.5] if len(v) == 4 else [-1.5, -0.5, 0.5, 1.5]
        residual = np.sort(local.real) - np.repeat(want, 2) * PITCH
        if np.max(np.abs(residual)) > 0.00038:
            continue
        if center[1] < -0.045:
            objects.append(Part(kind, color, tuple(center.tolist()), angle))
    return objects


def position(block):
    return np.asarray(block["pos"][:2], dtype=float)


def assignment(source, goals):
    if len(source) < len(goals):
        raise ValueError("unobserved inventory")
    costs = np.full((len(goals), len(source)), 1e5)
    for i, g in enumerate(goals):
        for j, p in enumerate(source):
            if (p.kind, p.color) == (g["type"], g["color"]):
                costs[i, j] = np.linalg.norm(np.asarray(p.xy) - position(g))
    a, b = linear_sum_assignment(costs)
    if np.max(costs[a, b]) > 2:
        raise ValueError("incomplete colour and size inventory")
    return [source[j] for j in b]


def half(block):
    dx, dy = (0.032, 0.016) if block["type"] == "brick_4x2" else (0.016, 0.016)
    return np.asarray((dy, dx) if int(round(block["rotation"][2] / 90)) % 2 else (dx, dy))


def layer(block):
    return int(round(block["pos"][2] / 0.0191))


def order(goals, picks):
    """Build in increasing height. Prefer broad supports at each height."""
    pending = set(range(len(goals)))
    placed = []
    xy = np.array(HOME[:2])
    while pending:
        choices = []
        for i in sorted(pending):
            g = goals[i]
            a = position(g)
            floor = layer(g)
            support = 0.0
            for j in placed:
                if layer(goals[j]) != floor - 1:
                    continue
                left = np.maximum(a - half(g), position(goals[j]) - half(goals[j]))
                right = np.minimum(a + half(g), position(goals[j]) + half(goals[j]))
                support += np.prod(np.maximum(0.0, right - left))
            if floor and support < 0.000001:
                continue
            ratio = support / (4 * np.prod(half(g))) if floor else 1.0
            choices.append((floor, -round(ratio, 4), np.linalg.norm(xy - picks[i].xy), i))
        if not choices:
            raise ValueError("no supported insertion found")
        _, _, _, i = min(choices)
        pending.remove(i)
        placed.append(i)
        xy = position(goals[i])
    return placed


def move(q, goal, speed, acc=5.0, at_least=0.035):
    """Fifth-order interpolation with velocity and inertial feedforward."""
    q = np.asarray(q)
    goal = np.asarray(goal)
    distance = np.linalg.norm(goal[:3] - q[:3])
    angle = abs(goal[3] - q[3])
    duration = max(
        at_least,
        1.875 * distance / speed,
        math.sqrt(5.78 * distance / acc),
        1.875 * angle / 5.0,
        math.sqrt(5.78 * angle / 29),
    )
    n = math.ceil(duration / DT)
    duration = n * DT
    t = np.arange(1, n + 1).reshape(-1, 1) / n
    delta = goal - q
    pos = q + (t**3 * (10 + t * (-15 + 6 * t))) * delta
    vel = 30 * t**2 * (1 - t) ** 2 * delta / duration
    accel = 60 * t * (1 - t) * (1 - 2 * t) * delta / duration**2
    k, d = np.array([*GAINS[:4], *([GAINS[4]] * 4)]).T
    inertia = np.array([2.498, 0.898, 0.398, 0.000146, 0.012, 0.012, 0.012, 0.012])
    cmd = pos + vel * (d / k) + accel * (inertia / k)
    cmd[:, 2] += BIAS
    cmd[:, 4:] = np.clip(cmd[:, 4:], CLOSE, OPEN)
    return cmd


def command_list(goals, frame):
    observed = sense(*frame)
    objects = assignment(observed, goals)
    indices = order(goals, objects)
    high = max(0.143, TOP + (max(map(layer, goals)) + 2) * H + 0.05)
    q = np.array([*HOME, *[OPEN] * 4])
    plan = []
    for i in indices:
        block, pick = goals[i], objects[i]
        at = TOP + H + STUD
        put = at + layer(block) * H
        x, y = pick.xy
        a, b = position(block)
        rake = pick.yaw
        yaw = math.radians(block["rotation"][2])
        yaw = rake + wrap(yaw - rake, math.pi / 2 if block["type"] == "brick_2x2" else math.pi)
        if abs(yaw) > 1.7:
            yaw -= math.copysign(math.pi, yaw)
        stages = []

        def line(label, point, g, speed=0.88, acc=5.0, minimum=0.03):
            nonlocal q
            next_q = np.asarray([*point, g, g, g, g])
            stages.append((label, move(q, next_q, speed, acc, minimum)))
            q = next_q

        def hold(label, time):
            line(label, q[:4], q[-1], minimum=time)

        line("approach", (x, y, high, rake), OPEN)
        line("lower", (x, y, at + 0.00016, rake), OPEN, 0.42)
        hold("align", 0.025)
        line("grasp", q[:4], CLOSE, minimum=0.068)
        hold("close", 0.088)
        line("lift", (x, y, high, rake), CLOSE, 0.47)
        line("carry", (a, b, high, yaw), CLOSE, 1.1)
        line("lower full", (a, b, put + 0.006, yaw), CLOSE, 0.42)
        line("insert", (a, b, put + 0.00007, yaw), CLOSE, 0.075, 2.0)
        hold("seat", 0.05)
        line("release", q[:4], OPEN, minimum=0.068)
        hold("clear", 0.092)
        line("depart", (a, b, high, yaw), OPEN, 0.50)
        plan.append((i, pick, stages))
    return plan
