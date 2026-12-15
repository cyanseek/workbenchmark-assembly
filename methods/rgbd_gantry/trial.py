"""Single continuous simulation, with the controller run in a separate interpreter."""

from __future__ import annotations

import hashlib
from time import perf_counter

import mujoco
import numpy as np
from mj_bridge.perception import capture_frame

from calibration import DT, HEIGHT, WIDTH
from judge import bodies, forces, match, measure, score
from workcell import build, setup


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def execute(m, d, goals, ids, plan, keep=20):
    robots = int(m.body("X").id)
    jaws = {int(m.body("jaw" + str(i)).id) for i in range(4)}
    histories = []
    contacts = []
    stages = []
    ticks = 0
    depth = 0.0

    def sample():
        if keep and ticks % keep == 0:
            histories.append(d.qpos.copy())

    def jaw_contacts(part):
        hit = set()
        touching = False
        for x, y in m.geom_bodyid[d.contact.geom]:
            if x == part and y in jaws:
                hit.add(int(y))
            if y == part and x in jaws:
                hit.add(int(x))
            if max(x, y) >= robots and min(x, y) < robots:
                touching = True
        return len(hit), touching

    for idx, _, subplan in plan:
        body = ids[idx]
        tree = int(m.body_treeid[body])
        # Standard MuJoCo wake policy. This does not move any body or apply force.
        m.tree_sleep_policy[tree] = mujoco.mjtSleepPolicy.mjSLEEP_NEVER
        info = dict(goal=int(idx), min_contacts=4, max_velocity=0.0, released=True, held=True)
        for name, cmd in subplan:
            t0 = ticks
            for step, u in enumerate(cmd):
                sample()
                d.ctrl[:] = u
                mujoco.mj_step(m, d)
                ticks += 1
                if d.ncon:
                    depth = max(depth, -float(d.contact.dist.min()))
                if name == "clear" and step >= len(cmd) - round(0.08 / DT):
                    if step % 5 == 0:
                        _, touch = jaw_contacts(body)
                        if touch:
                            info["released"] = False
                    if float(np.min(d.qpos[-4:])) < 0.0149:
                        info["released"] = False
                    info["max_velocity"] = max(
                        info["max_velocity"], float(np.max(np.abs(d.qvel[-4:])))
                    )
                if name in {"lift", "carry", "lower full"} and step % 20 == 0:
                    held, _ = jaw_contacts(body)
                    info["min_contacts"] = min(info["min_contacts"], held)
                    if held < 2:
                        info["held"] = False
            stages.append((int(idx), name, t0, ticks))
            if not np.all(np.isfinite(d.qpos)) or any(q.number for q in d.warning):
                raise RuntimeError("unstable dynamics")
        if info["max_velocity"] > 0.002:
            info["released"] = False
        if info["released"] and info["held"]:
            m.tree_sleep_policy[tree] = mujoco.mjtSleepPolicy.mjSLEEP_ALLOWED
        contacts.append(info)
    m.tree_sleep_policy[:] = mujoco.mjtSleepPolicy.mjSLEEP_NEVER
    checks = []
    clear = True
    for _ in range(2):
        history = []
        n = round(0.5 / DT)
        for j in range(n):
            sample()
            mujoco.mj_step(m, d)
            ticks += 1
            if d.ncon:
                depth = max(depth, -float(d.contact.dist.min()))
            if d.ncon and (m.geom_bodyid[d.contact.geom] >= robots).any():
                clear = False
            if j >= n - round(0.05 / DT):
                history.append(forces(m, d, ids)[1])
        mujoco.mj_forward(m, d)
        checks.append(measure(m, d, goals, ids, history))
    if not np.all(np.isfinite(d.qpos)) or any(q.number for q in d.warning):
        raise RuntimeError("unstable settlement")
    assert abs(d.time - (ticks * DT + 0.1)) < 1e-6
    motion = dict(
        clear_settlement=clear,
        held=all(r["held"] for r in contacts),
        released=all(r["released"] for r in contacts),
        checks=contacts,
        max_penetration_mm=depth * 1000,
        steps=ticks,
        simulation_seconds=float(d.time),
    )
    record = score(*checks, motion)
    record.update(motion=motion, snapshots=checks, stages=stages)
    return record, np.asarray(histories)


def clean_task(goals):
    return [{key: block[key] for key in ("pos", "rotation", "color", "type")} for block in goals]


def trial(initial, goals, policy, keep=20, clock=None):
    if clock is None:
        clock = {}
    tick = perf_counter()
    xml = build("assembly", initial)
    m, d = setup(xml, len(initial))
    start = perf_counter()
    with mujoco.Renderer(m, height=HEIGHT, width=WIDTH, max_geom=m.ngeom + 20) as renderer:
        frame = capture_frame(m, d, renderer)
    vision = perf_counter()
    clock.update(setup_s=start - tick, sensing_s=vision - start)
    plan = policy(clean_task(goals), frame)
    solve = perf_counter()
    clock.update(plan_s=solve - start)
    assoc, error = match(initial, goals, plan)
    ids = bodies(m, assoc)
    result, states = execute(m, d, goals, ids, plan, keep)
    finish = perf_counter()
    clock.update(assoc=assoc)
    result.update(
        wall_s=finish - tick,
        plan_s=solve - start,
        sensing_s=vision - start,
        setup_s=start - tick,
        execute_s=finish - solve,
        initial_error_mm=1000 * error,
        bricks=len(goals),
        xml_sha256=digest(xml.encode()),
        observation_sha256=digest(b"".join(f.tobytes() for f in frame)),
        trajectory_sha256=digest(states.tobytes()),
        stride=keep,
        command_sha256=digest(b"".join(u.tobytes() for _, _, phases in plan for _, u in phases)),
    )
    return result, states, xml
