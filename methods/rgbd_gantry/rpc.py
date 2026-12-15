"""Typed, length-limited evaluation interface. The worker sees the goal and RGB-D only."""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def read(stream):
    head = stream.read(8)
    if not head:
        return None
    (n,) = struct.unpack("<Q", head)
    if not 0 < n < 128 * 1024 * 1024:
        raise ValueError("invalid length")
    b = stream.read(n)
    if len(b) != n:
        raise EOFError()
    return b


def send(stream, **arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    data = buf.getvalue()
    stream.write(struct.pack("<Q", len(data)))
    stream.write(data)
    stream.flush()


class Worker:
    def __init__(self):
        # Launch in a separate directory. No dataset path, IDs, scene objects
        # or benchmark parameters are supplied to the controller.
        self.proc = subprocess.Popen(
            [sys.executable, "-B", "-I", str(Path(__file__).resolve()), "worker"],
            cwd=Path(__file__).resolve().parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={
                k: v
                for k, v in os.environ.items()
                if k
                in (
                    "LANG",
                    "LC_ALL",
                    "PATH",
                    "PYTHONUTF8",
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                )
            },
        )
        if self.proc.stdout.readline() != b"RGBD/1\n":
            raise RuntimeError("worker startup")

    def __call__(self, goals, frame):
        rgb, z, k, t = frame
        send(self.proc.stdin, task=json.dumps(goals), rgb=rgb, depth=z, intrinsics=k, transform=t)
        response = read(self.proc.stdout)
        if response is None:
            raise RuntimeError("worker disconnected")
        with np.load(io.BytesIO(response), allow_pickle=False) as bundle:
            meta = json.loads(str(bundle["description"]))
            if "error" in meta:
                raise ValueError(meta["error"])
            commands = bundle["commands"]
            assert commands.ndim == 2 and commands.shape[1] == 8 and np.isfinite(commands).all()
        parts = []
        idx = 0
        for item in meta["plan"]:
            actions = []
            for label, n in item["phases"]:
                assert isinstance(n, int) and n > 0
                actions.append((label, commands[idx : idx + n]))
                idx += n
            parts.append((item["slot"], SimpleNamespace(**item["source"]), actions))
        assert idx == len(commands)
        return parts

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait(timeout=20) != 0:
            raise RuntimeError("worker termination")


def serve():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from controller import command_list

    assert "mujoco" not in sys.modules and "workcell" not in sys.modules
    print("RGBD/1", flush=True)
    while True:
        data = read(sys.stdin.buffer)
        if data is None:
            return
        with np.load(io.BytesIO(data), allow_pickle=False) as b:
            assert set(b.files) == {"task", "rgb", "depth", "intrinsics", "transform"}
            frame = [b[k] for k in ("rgb", "depth", "intrinsics", "transform")]
            goals = json.loads(str(b["task"]))
            assert all(set(g) == {"type", "color", "pos", "rotation"} for g in goals)
        try:
            result = command_list(goals, frame)
        except ValueError as exc:
            send(sys.stdout.buffer, description=json.dumps(dict(error=str(exc))))
            continue
        plans = []
        actions = []
        for i, est, commands in result:
            plans.append(
                dict(slot=i, source=vars(est), phases=[(n, len(array)) for n, array in commands])
            )
            actions.extend(array for n, array in commands)
        send(
            sys.stdout.buffer,
            description=json.dumps(dict(plan=plans)),
            commands=np.concatenate(actions),
        )


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] != "worker":
        raise SystemExit("Expected worker mode")
    serve()
