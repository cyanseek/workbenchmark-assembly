"""Render exact, evenly sampled qpos from the archived continuous run."""

import argparse
import json
import math
import subprocess
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path

import mujoco
import numpy as np


def load(root, case):
    trial = json.loads((root / "items" / (case + ".json")).read_bytes())
    with np.load(root / "replays" / (case + ".npz"), allow_pickle=False) as replay:
        seq = replay["q"]
        xml = str(replay["xml"])
    assert sha256(xml.encode()).hexdigest() == trial["xml_sha256"]
    assert sha256(seq.tobytes()).hexdigest() == trial["trajectory_sha256"]
    return trial, seq, xml


class Replay:
    def __init__(self, xml, width, height, studio=False):
        root = ET.fromstring(xml)
        render = root.find("visual/global")
        render.set("offwidth", str(width))
        render.set("offheight", str(height))
        render.set("fovy", "32")
        if studio:
            # Render pass only. No scene created here goes back to the simulator.
            # Tighter shadow volume for the 1 m work surface.
            root.find("visual/map").set("shadowclip", "0.88")
            world = root.find("worldbody")
            light = world.find("light")
            light.set("castshadow", "true")
            light.set("diffuse", ".53 .52 .48")
            light.set("specular", ".22 .22 .22")
            light.set("dir", ".45 .35 -1")
            head = root.find("visual/headlight")
            head.set("ambient", ".39 .415 .455")
            head.set("diffuse", ".295 .295 .30")
            ET.SubElement(
                world,
                "light",
                pos=".8 .45 .66",
                dir="-.73 -.7 -.46",
                directional="true",
                diffuse=".14 .17 .20",
                specular=".13 .14 .15",
                castshadow="false",
            )
            ET.SubElement(
                world,
                "geom",
                type="plane",
                size="0 0 .1",
                rgba=".08 .105 .13 1",
                contype="0",
                conaffinity="0",
            )
            for g in world.findall(".//geom"):
                if (
                    g.get("type") == "cylinder"
                    and g.get("size") == "0.0042 0.002"
                    and g.get("group") != "4"
                ):
                    g.set(
                        "rgba",
                        ".43 .53 .59 1" if g.get("rgba") == ".53 .65 .71 1" else g.get("rgba"),
                    )
        self.m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d = mujoco.MjData(self.m)
        self.renderer = mujoco.Renderer(
            self.m, width=width, height=height, max_geom=self.m.ngeom + 32
        )
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[4] = 0

    def view(self, q, point, distance, azimuth, elevation):
        self.d.qpos[:] = q
        mujoco.mj_forward(self.m, self.d)
        c = self.cam
        c.lookat[:] = point
        c.distance = distance
        c.azimuth = azimuth
        c.elevation = elevation
        self.renderer.update_scene(self.d, camera=c, scene_option=self.opt)
        return self.renderer.render()

    def close(self):
        self.renderer.close()


def camera(tag, q, progress=0.0):
    if tag == "wide":
        return (0.225, -0.078, 0.143), 1.515, 74, -20
    if tag == "near":
        return (0, 0.148, 0.088), 0.492, 124, -33
    if tag == "macro":
        return (0, 0.148, 0.077), 0.314, 122, -26.0
    if tag == "follow":
        pos = q[-8:-5].copy()
        pos[2] = max(0.078, pos[2] - 0.006)
        return pos, 0.43, 119, -34.0
    raise ValueError(tag)


def sequence(record, frames, frame):
    """A shot list, in order. Use a wide view to establish both plates,
    lock onto the moving jaws, then inspect the assembly at insertion.
    """
    steps = frame * record["stride"]
    starts = [lo for _, name, lo, _ in record["stages"] if name == "approach"]
    carries = [(lo, hi) for _, name, lo, hi in record["stages"] if name == "carry"]
    slot = sum(x <= steps for x in starts) - 1
    last = len(starts) - 1
    q = frames[frame]
    release = carries[slot][1]
    if (slot == last or slot % 3 == 1) and steps >= release:
        xyz = np.asarray([x["position"] for x in record["snapshots"][-1]["poses"]])
        xy = (xyz.min(0) + xyz.max(0)) / 2
        xy[2] = max(0.075, xy[2] + 0.016)
        size = float(np.max(np.ptp(xyz[:, :2], axis=0)))
        arc = min(1.0, max(0.0, (steps - release) / (record["motion"]["steps"] - release)))
        yaw = 119.0 - 37.0 * (arc * arc * (3.0 - 2.0 * arc)) if slot == last else 124.0
        return xy, max(0.346, 1.98 * (size + 0.098)), yaw, -31.0
    if slot % 6 == 3:
        return (0.225, -0.078, 0.115), 1.49, 104, -24
    if slot % 6 == 0:
        return camera("wide", q)
    return camera("follow", q)


def movie(root, case, dest, mode, width=1280, height=720, stride=4, studio=False):
    r, q, xml = load(root, case)
    assert not dest.exists() and r["stride"] == 20
    assert stride in (1, 2, 4, 5, 8, 12, 16)
    stream = Replay(xml, width, height, studio=studio)
    command = [
        "ffmpeg",
        "-nostdin",
        "-n",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-framerate",
        "25",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            for i in range(0, len(q), stride):
                view = sequence(r, q, i) if mode == "sequence" else camera(mode, q[i], i / len(q))
                pic = stream.view(q[i], *view)
                proc.stdin.write(pic.tobytes())
        if proc.returncode:
            raise RuntimeError("ffmpeg failed")
    finally:
        stream.close()
    print(case, mode, math.ceil(len(q) / stride), "frames", stride / 4, "x playback")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("case")
    p.add_argument("dest", type=Path)
    p.add_argument("--mode", default="wide")
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--studio", action="store_true")
    args = p.parse_args()
    movie(args.run, args.case, args.dest, args.mode, stride=args.stride, studio=args.studio)
