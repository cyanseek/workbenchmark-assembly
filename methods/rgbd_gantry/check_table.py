"""Recompute public aggregate metrics from the per-task records, using only stdlib."""

import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import fmean


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11)


def flag(v):
    assert v in ("True", "False")
    return v == "True"


def verify_motion(row, proof):
    parts = int(row["bricks"])
    assert parts == proof["parts"]
    assert proof["frames"] == (int(row["steps"]) + 19) // 20
    for k in ("observation_sha256", "command_sha256", "trajectory_sha256"):
        assert re.fullmatch("[a-f0-9]{64}", row[k]), (row["case"], k)
    assert row["trajectory_sha256"] == proof["trajectory_sha256"]
    assert re.fullmatch("[a-f0-9]{64}", proof["sha256"])
    assert close(float(row["simulation_seconds"]), int(row["steps"]) * 0.0005 + 0.1)
    safe = all(flag(row[k]) for k in ("held", "released", "clear_settlement"))
    safe = safe and float(row["max_penetration_mm"]) <= 0.5
    assert flag(row["safety_checks"]) == safe
    literal = manufactured = safe
    for prefix in ("early_", ""):
        main, present, seated, poses, native = [
            int(row[prefix + k])
            for k in ("main_component", "present", "seated", "literal_poses", "native_poses")
        ]
        assert 0 <= main <= present <= parts and 0 <= seated <= parts
        assert 0 <= poses <= parts and 0 <= native <= parts
        settled = main == seated == parts and not flag(row[prefix + "robot_touch"])
        literal = literal and settled and poses == parts
        manufactured = manufactured and settled and native == parts
    assert close(float(row["stability_violation"]), 1 - main / max(1, present))
    assert flag(row["success"]) == literal and flag(row["physical_success"]) == manufactured
    if literal:
        assert not proof["flagged"] and proof["peak_m_s"] <= 1.6
        for key in ("transfer_xy_mm", "transfer_z_mm", "end_gap_mm", "drift_mm"):
            assert 0 <= proof[key] <= 1


def audit(path):
    with (path / "tasks.csv").open(encoding="utf8", newline="") as stream:
        data = list(csv.DictReader(stream))
    tasks = [f"t{t}-{n:03d}" for t in range(1, 5) for n in range(1, 101)]
    assert [item["case"] for item in data] == tasks
    totals = json.loads((path / "summary.json").read_bytes())
    traces = json.loads((path / "traces.json").read_bytes())
    motion = {x["case"]: x for x in traces["items"]}
    assert len(motion) == len(traces["items"]) == traces["report"]["checked"]
    assert set(motion) == {x["case"] for x in data if not x["error_type"]}
    assert sorted(set(tasks) - set(motion)) == sorted(traces["report"]["errors"])
    assert sum(x["frames"] for x in motion.values()) == traces["report"]["frames"]
    for key, value in traces["report"]["maxima"].items():
        assert value == max(x[key] for x in motion.values())
    assert sorted(x["case"] for x in motion.values() if x["flagged"]) == sorted(
        traces["report"]["flagged"]
    )
    assert set(totals) == {"tier1", "tier2", "tier3", "tier4", "overall"}
    for row in data:
        count = int(row["connections"])
        correct = int(row["correct_connections"])
        assert (
            count > 0
            and 0 <= correct <= count
            and close(correct / count, float(row["execution_accuracy"]))
        )
        assert 0 <= float(row["stability_violation"]) <= 1
        assert 0 <= float(row["plan_s"]) <= float(row["wall_s"]) < math.inf
        assert re.fullmatch("[a-f0-9]{64}", row["target_sha256"])
        win = flag(row["success"])
        safe = flag(row["safety_checks"])
        if row["error_type"]:
            assert not win and not safe and not correct and float(row["stability_violation"]) == 1
            assert not flag(row["physical_success"])
            assert not row["steps"] and not row["trajectory_sha256"]
            continue
        verify_motion(row, motion[row["case"]])
    for name, start in [
        ("tier1", 0),
        ("tier2", 100),
        ("tier3", 200),
        ("tier4", 300),
        ("overall", None),
    ]:
        subset = data if start is None else data[start : start + 100]
        result = totals[name]

        def mean(key, scale=1):
            return scale * fmean(float(t[key]) for t in subset)

        hits = sum(flag(t["success"]) for t in subset)
        valid = [t for t in subset if not t["error_type"]]
        measures = dict(
            tasks=len(subset),
            solved=hits,
            success_pct=100 * hits / len(subset),
            accuracy_pct=mean("execution_accuracy", 100),
            planning_s=mean("plan_s"),
            wall_s=mean("wall_s"),
            violation_pct=mean("stability_violation", 100),
            blocks=sum(int(t["bricks"]) for t in subset),
            correct_blocks=sum(int(t["literal_poses"] or 0) for t in subset),
            correct_connections=sum(int(t["correct_connections"]) for t in subset),
            connections=sum(int(t["connections"]) for t in subset),
            manufactured=sum(flag(t["physical_success"]) for t in subset),
            errors=sum(bool(t["error_type"]) for t in subset),
            steps=sum(int(t["steps"] or 0) for t in subset),
            physics_s=math.fsum(float(t["simulation_seconds"] or 0) for t in subset),
            max_xy_mm=max(float(t[p + "worst_xy_mm"]) for t in valid for p in ("early_", "")),
            max_initial_mm=max(float(t["initial_error_mm"]) for t in valid),
            max_penetration_mm=max(float(t["max_penetration_mm"]) for t in valid),
        )
        assert set(result) == set(measures)
        for k, v in measures.items():
            assert close(result[k], v), (name, k, result[k], v)
        print(
            f"| {name} | {hits}/{len(subset)} | {measures['success_pct']:.2f} | "
            f"{measures['accuracy_pct']:.2f} | {measures['planning_s']:.3f} | "
            f"{measures['wall_s']:.2f} | {measures['violation_pct']:.3f} |"
        )
    assert totals["overall"]["blocks"] == 2009 and totals["overall"]["connections"] == 1836
    return totals


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    audit(p.parse_args().report)
