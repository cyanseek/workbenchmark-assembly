"""A camera-equipped Cartesian workbench for the 400 public WorkBenchMark tasks.

Only the evaluator constructs this scene. The arm is a rigid four-axis
Cartesian carriage with four symmetric motorized jaws. No state changes,
constraints or scripted block motion during execution.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from mj_bridge.scene_builder import COLLISION_Z_OFFSET, STUD_RADIUS, add_hollow_brick_geoms

from calibration import BIAS, DT, GAINS, HEIGHT, HOME, OPEN, PITCH, TOP, WIDTH, H


def seq(v):
    return " ".join(f"{x:.12g}" for x in v)


def item(parent, kind, **attributes):
    return ET.SubElement(
        parent,
        kind,
        {
            k: seq(v) if isinstance(v, (list, tuple, np.ndarray)) else str(v)
            for k, v in attributes.items()
        },
    )


BRICK = dict(
    red=(0.80, 0.040, 0.052, 1),
    blue=(0.02, 0.19, 0.86, 1),
    green=(0.03, 0.55, 0.16, 1),
    yellow=(0.99, 0.72, 0.04, 1),
)
STEEL = ".32 .40 .44 1"
ALLOY = ".68 .72 .76 1"
BLUE = ".08 .28 .44 1"
RUBBER = ".065 .080 .095 1"


def prepare(name, width=WIDTH, height=HEIGHT):
    root = ET.Element("mujoco", model=name)
    item(root, "compiler", angle="radian", autolimits="true")
    option = item(
        root,
        "option",
        timestep=DT,
        integrator="implicitfast",
        solver="Newton",
        gravity=(0, 0, -9.81),
        cone="pyramidal",
        impratio=1,
        iterations=100,
        tolerance=1e-10,
    )
    item(option, "flag", sleep="enable")
    item(root, "size", memory="48M")
    visual = item(root, "visual")
    item(visual, "global", offwidth=width, offheight=height)
    item(visual, "quality", offsamples=4, shadowsize=2048, numslices=32, numstacks=16, numquads=4)
    item(
        visual,
        "headlight",
        ambient=(0.41, 0.41, 0.41),
        diffuse=(0.45, 0.45, 0.45),
        specular=(0.015, 0.015, 0.015),
    )
    item(visual, "map", znear=".005", zfar=5)
    world = item(root, "worldbody")
    item(
        world,
        "light",
        pos=(-0.15, -0.22, 1.12),
        dir=(0.45, 0.24, -1),
        directional="true",
        diffuse=(0.32, 0.32, 0.32),
        specular=(0.06, 0.06, 0.06),
        castshadow="false",
    )
    item(world, "camera", name="realsense", pos=(0.334, -0.246, 0.93), fovy=28.7)
    item(world, "camera", name="overview", pos=(0.208, -0.054, 1.24), fovy=46)
    item(
        world,
        "camera",
        name="side",
        pos=(0.72, -0.98, 0.94),
        xyaxes=(0.89, 0.456, 0, -0.315, 0.607, 0.731),
        fovy=44,
    )
    # The table spans 1 x 1 m. The active plates lie strictly inside it.
    item(
        world,
        "geom",
        name="bench",
        type="box",
        pos=(0.262, 0, 0.012),
        size=(0.5, 0.5, 0.012),
        rgba=".19 .24 .27 1",
    )
    plate_base = TOP - 0.006
    item(world, "geom", type="box", pos=(0, 0.148, 0.029), size=(0.191, 0.191, 0.005), rgba=RUBBER)
    assembly = item(world, "body", name="assembly", pos=(0, 0.148, plate_base))
    item(
        assembly,
        "geom",
        type="box",
        pos=(0, 0, 0.003),
        size=(0.192, 0.192, 0.003),
        rgba=".44 .54 .60 1",
    )
    for x in range(24):
        for y in range(24):
            item(
                assembly,
                "geom",
                type="cylinder",
                pos=((x - 11.5) * PITCH, (y - 11.5) * PITCH, 0.008),
                size=(STUD_RADIUS, 0.002),
                rgba=".53 .65 .71 1",
            )
    # Two covered pick plates. The unmodified recorded locations are continuous,
    # so loose parts must rest on a flat cover rather than on individual studs.
    for index, x in enumerate((0.142, 0.526)):
        item(
            world,
            "geom",
            type="box",
            pos=(x, -0.246, 0.0265),
            size=(0.191, 0.191, 0.0025),
            rgba=RUBBER,
        )
        pick = item(world, "body", name=f"feed{index}", pos=(x, -0.246, TOP - 0.011))
        item(pick, "geom", type="box", pos=(0, 0, 0.003), size=(0.192, 0.192, 0.003), rgba=STEEL)
        for i in range(24):
            for j in range(24):
                # Studs are under the cover and cannot contact an object.
                item(
                    pick,
                    "geom",
                    type="cylinder",
                    pos=((i - 11.5) * PITCH, (j - 11.5) * PITCH, 0.008),
                    size=(STUD_RADIUS, 0.002),
                    rgba=STEEL,
                    contype=0,
                    conaffinity=0,
                    group=4,
                )
        item(
            pick,
            "geom",
            type="box",
            pos=(0, 0, 0.0105),
            size=(0.192, 0.192, 0.0005),
            rgba=".57 .59 .60 1",
        )
    return root, world


def gantry(root, world):
    act = item(root, "actuator")

    def axis(parent, name, pos, ax, home, limits, maxforce, kp, kv, mass, inertia, hinge=False):
        body = item(parent, "body", name=name, pos=pos)
        item(
            body,
            "joint",
            name=name,
            type="hinge" if hinge else "slide",
            axis=ax,
            range=limits,
            ref=home,
            margin=0,
        )
        item(body, "inertial", pos=(0, 0, 0), mass=mass, diaginertia=(inertia,) * 3)
        item(
            act,
            "position",
            name=name,
            joint=name,
            kp=kp,
            kv=kv,
            ctrlrange=limits,
            forcerange=(-maxforce, maxforce),
        )
        return body

    def guide(body, pos, size, color):
        item(body, "geom", type="box", pos=pos, size=size, rgba=color)

    # Fixed posts and bridge tracks lie at the edges of the usable area.
    for x in (-0.220, 0.744):
        for y in (-0.478, 0.478):
            guide(world, (x, y, 0.258), (0.012, 0.012, 0.235), STEEL)
    for y in (-0.478, 0.478):
        guide(world, (0.262, y, 0.50), (0.49, 0.013, 0.011), STEEL)
    a = axis(
        world,
        "X",
        (HOME[0], 0, 0.535),
        (1, 0, 0),
        HOME[0],
        (-0.194, 0.704),
        60,
        *GAINS[0],
        1.6,
        0.095,
    )
    guide(a, (-0.038, 0, 0), (0.017, 0.492, 0.019), BLUE)
    b = axis(
        a,
        "Y",
        (0, HOME[1], -0.048),
        (0, 1, 0),
        HOME[1],
        (-0.433, 0.417),
        45,
        *GAINS[1],
        0.50,
        0.0008,
    )
    guide(b, (-0.036, 0, 0.003), (0.022, 0.03, 0.026), ALLOY)
    c = axis(
        b,
        "Z",
        (0, 0, HOME[2] - 0.487),
        (0, 0, 1),
        HOME[2],
        (0.048, 0.285),
        24,
        *GAINS[2],
        0.23,
        0.003,
    )
    item(c, "geom", type="cylinder", pos=(0, 0, 0.264), size=(0.013, 0.235), rgba=ALLOY)
    hand = axis(
        c, "theta", (0, 0, 0), (0, 0, 1), 0, (-1.85, 1.85), 1.7, *GAINS[3], 0.12, 0.000133, True
    )
    guide(hand, (0, 0, 0.021), (0.021, 0.021, 0.009), BLUE)
    guide(hand, (0, 0, 0.006), (0.0108, 0.0108, 0.0059), STEEL)
    for i, (x, y) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        # Each jaw closes on a pair of studs within the central 2 x 2 pattern.
        finger = axis(
            hand,
            f"jaw{i}",
            (x * (OPEN + 0.001), y * (OPEN + 0.001), 0),
            (x, y, 0),
            OPEN,
            (0.0108, 0.0164),
            4,
            *GAINS[4],
            0.012,
            0.0000028,
        )
        item(
            finger,
            "geom",
            type="box",
            pos=(0, 0, 0.0045),
            rgba=RUBBER,
            size=(0.001 if x else 0.0105, 0.001 if y else 0.0105, 0.00765),
            solref=".0018 1",
            solimp=".95 .999 .0004",
            condim=4,
            friction="1.25 .0004 .00004",
            priority=2,
        )
    return act


def build(name, initial, profile="plastic"):
    if profile not in ("plastic", "loose"):
        raise ValueError(profile)
    root, world = prepare(name)
    meshes = {}
    if profile == "plastic":
        from mj_bridge.plastic_contact import add_clutch_fit

        # The same stiff supports and micron picking-surface margin as
        # scene_builder's plastic contact profile.
        for b in world.findall("body"):
            for g in b.findall("geom"):
                if g.get("type") != "box":
                    continue
                g.set("priority", "3")
                g.set("solref", ".0011 1")
                g.set("solimp", ".9999 .9999 .0001")
                if b.get("name", "").startswith("feed"):
                    g.set("margin", ".000001")
    for i, block in enumerate(initial):
        yaw = math.radians(block["target"]["yaw_deg"])
        x, y, _ = block["target"]["position"]
        # The upstream body origin is offset from its mass centre.
        b = item(
            world,
            "body",
            name="part" + str(i),
            pos=(x, y, TOP + H / 2 - COLLISION_Z_OFFSET),
            quat=(math.cos(yaw * 0.5), 0, 0, math.sin(yaw * 0.5)),
        )
        item(b, "freejoint")
        add_hollow_brick_geoms(b, block["type"])
        if profile == "plastic":
            for mesh in add_clutch_fit(b, block["type"]):
                key = mesh.get("name")
                if key in meshes:
                    assert ET.tostring(mesh) == ET.tostring(meshes[key])
                meshes[key] = mesh
        for shape in b.findall("geom"):
            shape.set("rgba", seq(BRICK[block["color"]]))
    if meshes:
        item(root, "asset").extend(meshes.values())
    gantry(root, world)
    return ET.tostring(root, encoding="unicode")


def setup(xml, count):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    m.tree_sleep_policy[m.body_treeid[m.body("X").id]] = mujoco.mjtSleepPolicy.mjSLEEP_NEVER
    assert m.nu == 8 and m.njnt == count + 8 and not m.neq and not m.ntendon
    assert np.allclose(d.qpos[-8:], list(HOME) + [OPEN] * 4)
    d.ctrl[:] = [*HOME, *([OPEN] * 4)]
    d.ctrl[2] += BIAS
    mujoco.mj_step(m, d, nstep=round(0.1 / DT))
    mujoco.mj_forward(m, d)
    return m, d
