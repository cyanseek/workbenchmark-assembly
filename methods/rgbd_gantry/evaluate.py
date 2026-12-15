"""Run all published WorkBenchMark tasks once using a separate RGB-D worker.

Run this from a clean checkout. Each task has a single, write-once entry.
Never use this module in the robot policy.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
import traceback
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import mujoco
import numpy as np
from mj_bridge import benchmark_core
from OpenGL import GL

from check_catalog import raw
from judge import main_component, requested
from rpc import Worker
from trial import digest, trial

HERE = Path(__file__).resolve().parent
CATALOG = "589b3b930a290e479adf0c2ab0d100e2c96cb915"
ROBOT = "c008edecdee8753ce5b63eecdea647f35759d158"
FROZEN = (
    "calibration",
    "controller",
    "rpc",
    "workcell",
    "judge",
    "trial",
    "check_catalog",
    "evaluate",
)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pin(repo, expected):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    if git("rev-parse", "HEAD") != expected:
        raise RuntimeError("unexpected upstream version")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise RuntimeError("dirty checkout")


def verify(root):
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    pin(root, CATALOG)
    pin(Path(benchmark_core.__file__).resolve().parents[3], ROBOT)
    assert mujoco.__version__ == "3.11.0"
    assert os.environ.get("PYTHONHASHSEED") == "0"
    return {s + ".py": digest((HERE / (s + ".py")).read_bytes()) for s in FROZEN}


def inventory(root):
    """Enumerate the entire catalogue. Only collect evaluator input digests here."""
    rows = []
    for tier in range(1, 5):
        for i in range(1, 101):
            name = f"tier{tier}/task_{i:03d}.yaml"
            target = root / "benchmark_tasks" / name
            layout = root / "ground_truth" / name
            goals = raw(target)["blocks"]
            es, _, _ = requested(goals)
            assert es and len(main_component(range(len(goals)), es)) == len(goals)
            rows.append(
                dict(
                    tier=tier,
                    index=i,
                    file=name,
                    case=f"t{tier}-{i:03d}",
                    bricks=len(goals),
                    connections=len(es),
                    target_sha256=digest(target.read_bytes()),
                    evaluation_sha256=digest(layout.read_bytes()),
                )
            )
    return rows


def inputs(root, row):
    target = root / "benchmark_tasks" / row["file"]
    layout = root / "ground_truth" / row["file"]
    assert digest(target.read_bytes()) == row["target_sha256"]
    assert digest(layout.read_bytes()) == row["evaluation_sha256"]
    goals = raw(target)["blocks"]
    recorded = raw(layout)
    assert recorded["blocks"] == goals
    initial = benchmark_core.normalize_product(dict(blocks=recorded["initial_blocks"]))["blocks"]
    return initial, goals


def save(path, data):
    # No in-place replacement. A truncated file also prevents a silent rerun.
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, sort_keys=True, ensure_ascii=True, allow_nan=False, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def environment():
    cpu = platform.machine()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    ctx = mujoco.GLContext(32, 32)
    try:
        ctx.make_current()
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        gl = GL.glGetString(GL.GL_VERSION).decode()
    finally:
        ctx.free()
    return dict(
        cpu=cpu,
        os=platform.system(),
        release=platform.release(),
        python=platform.python_version(),
        renderer=renderer,
        opengl=gl,
        packages={
            n: version(n) for n in ("mujoco", "numpy", "scipy", "PyYAML", "trimesh", "PyOpenGL")
        },
        threads={
            n: os.getenv(n)
            for n in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "LP_NUM_THREADS",
            )
        },
    )


def evaluate_one(row, initial, goals, w, out):
    case = row["case"]
    clock = {}
    started = now()
    start = time.perf_counter()
    try:
        details, q, xml = trial(initial, goals, w, clock=clock)
    except (ValueError, RuntimeError, AssertionError, FloatingPointError) as exc:
        elapsed = time.perf_counter() - start
        traceback.print_exc()
        info = str(exc).splitlines()
        # Failures retain a slot. Missing measurements get the conservative
        # execution and stability values and the elapsed time through failure.
        details = dict(
            error_type=type(exc).__name__,
            error=info[0][:100] if info else "",
            success=False,
            physical_success=False,
            safety_checks=False,
            correct_connections=0,
            execution_accuracy=0.0,
            stability_violation=1.0,
            wall_s=elapsed,
            plan_s=clock.get("plan_s", elapsed - clock.get("setup_s", 0.0)),
        )
    else:
        assert row["connections"] == details["connections"] and row["bricks"] == details["bricks"]
        with (out / "replays" / (case + ".npz")).open("xb") as f:
            np.savez_compressed(f, q=q, xml=xml, assignment=clock["assoc"])
    result = {**row, **details, "started": started, "ended": now()}
    save(out / "items" / (case + ".json"), result)
    return result


def main(root, out, resume):
    frozen = verify(root)
    rows = inventory(root)
    protocol = dict(
        dataset=CATALOG,
        robot=ROBOT,
        source=frozen,
        inputs=rows,
        system=environment(),
        stride=20,
        trial_count=400,
        seed=0,
    )
    if resume:
        assert json.loads((out / "plan.json").read_bytes()) == protocol
        assert not (out / "sealed.json").exists()
    else:
        out.mkdir(exist_ok=False, parents=True)
        for sub in ("items", "replays", "started"):
            (out / sub).mkdir()
        save(out / "plan.json", protocol)
    before = time.perf_counter()
    worker = Worker()
    print("Worker seconds", round(time.perf_counter() - before, 6), flush=True)
    wins = 0
    checks = {}
    try:
        for count, row in enumerate(rows, 1):
            case = row["case"]
            path = out / "items" / (case + ".json")
            flag = out / "started" / (case + ".json")
            if resume and flag.exists():
                result = json.loads(path.read_bytes())
                assert all(result[k] == v for k, v in row.items())
                assert json.loads(flag.read_bytes())["input"] == row
            else:
                initial, goals = inputs(root, row)
                save(flag, dict(input=row, started=now()))
                result = evaluate_one(row, initial, goals, worker, out)
            checks[case] = digest(path.read_bytes())
            wins += int(result["success"])
            print(
                case,
                count,
                wins,
                int(result["success"]),
                int(result["physical_success"]),
                result.get("error_type", "ok"),
                round(result["execution_accuracy"], 4),
                round(result["plan_s"], 3),
                round(result["wall_s"], 3),
                flush=True,
            )
    finally:
        worker.close()
    assert verify(root) == frozen and inventory(root) == rows
    assert len(checks) == 400 == len(list((out / "items").glob("*.json")))
    save(
        out / "sealed.json",
        dict(
            plan=digest((out / "plan.json").read_bytes()),
            items=checks,
            complete=now(),
            success=wins,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    main(a.dataset, a.out, a.resume)
