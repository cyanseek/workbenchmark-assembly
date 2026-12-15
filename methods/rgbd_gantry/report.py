"""Recompute the table from all sealed trial records with the standard library."""

import argparse
import csv
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import fmean


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def connected(verts, pairs):
    graph = {i: {i} for i in verts}
    for a, b in pairs:
        if a in graph and b in graph:
            group = graph[a] | graph[b]
            for p in group:
                graph[p] = group
    return max(map(len, graph.values()), default=0)


def verify(record):
    """Check the raw members and the arithmetic behind each score."""
    if "error_type" in record:
        assert not record["success"] and not record["physical_success"]
        assert record["execution_accuracy"] == 0 and record["stability_violation"] == 1
        return
    first, last = record["snapshots"]
    n = record["bricks"]
    motion = record["motion"]
    assert len(motion["checks"]) == n
    assert record["plan_s"] >= record["sensing_s"] > 0
    assert math.isclose(
        record["wall_s"], record["plan_s"] + record["setup_s"] + record["execute_s"]
    )
    assert math.isclose(motion["simulation_seconds"], 0.1 + 0.0005 * motion["steps"], abs_tol=1e-6)
    assert motion["steps"] == record["stages"][-1][-1] + 2000
    assert {e["goal"] for e in motion["checks"]} == set(range(n))
    assert motion["held"] == all(e["min_contacts"] >= 2 for e in motion["checks"])
    assert motion["released"] == all(e["released"] for e in motion["checks"])
    ok = (
        motion["held"]
        and motion["released"]
        and motion["clear_settlement"]
        and motion["max_penetration_mm"] <= 0.5
    )
    assert record["safety_checks"] == ok
    for snap in (first, last):
        assert snap["edges"] == record["connections"]
        assert snap["accurate"] == len(snap["accurate_pairs"])
        assert snap["contacts"] == len(snap["contact_pairs"])
        assert all(ab in snap["contact_pairs"] for ab in snap["accurate_pairs"])
        assert len(snap["poses"]) == len(snap["support_ratio"]) == n
        present = {
            i
            for i, q in enumerate(snap["poses"])
            if abs(q["position"][0]) <= 0.192
            and abs(q["position"][1] - 0.148) <= 0.192
            and q["position"][2] > 0.04
        }
        assert snap["present"] == len(present)
        main = connected(present, snap["contact_pairs"])
        assert main == snap["main_component"]
        assert math.isclose(snap["stability_violation"], 1.0 - main / max(1, len(present)))
        stable = main == n and snap["seated"] == n
        assert snap["anchored"] == stable
        if stable:
            assert min(snap["support_ratio"]) >= 0.8
        assert snap["success"] == (
            stable and not snap["robot_touch"] and snap["literal_poses"] == n
        )
        assert snap["physical_success"] == (
            stable and not snap["robot_touch"] and snap["native_poses"] == n
        )
    for metric in ("success", "physical_success"):
        assert record[metric] == (ok and first[metric] and last[metric])
    count = len(set(map(tuple, first["accurate_pairs"])) & set(map(tuple, last["accurate_pairs"])))
    assert record["correct_connections"] == count
    assert record["execution_accuracy"] == count / record["connections"]
    assert record["stability_violation"] == last["stability_violation"]


def records(root):
    if not __debug__:
        raise RuntimeError("requires assertions")
    plan = json.loads((root / "plan.json").read_bytes())
    seal = json.loads((root / "sealed.json").read_bytes())
    assert sha(root / "plan.json") == seal["plan"]
    items = seal["items"]
    assert set(items) == {f"t{t}-{i:03d}" for t in range(1, 5) for i in range(1, 101)}
    assert len(items) == plan["trial_count"] == len(plan["inputs"]) == 400
    assert set(items) == {f.stem for f in (root / "items").glob("*.json")}
    assert set(items) == {f.stem for f in (root / "started").glob("*.json")}
    rows = []
    for spec, case in zip(plan["inputs"], sorted(items), strict=True):
        assert case == spec["case"] == f"t{spec['tier']}-{spec['index']:03d}"
        assert json.loads((root / "started" / f"{case}.json").read_bytes())["input"] == spec
        path = root / "items" / f"{case}.json"
        assert sha(path) == items[case]
        row = json.loads(path.read_bytes())
        assert all(row[k] == v for k, v in spec.items())
        verify(row)
        rows.append(row)
    assert sum(r["success"] for r in rows) == seal["success"]
    return rows


def summary(rows):
    def mean(k):
        return fmean(r[k] for r in rows)

    measured = [r for r in rows if "motion" in r]
    return dict(
        tasks=len(rows),
        solved=sum(r["success"] for r in rows),
        success_pct=100 * mean("success"),
        accuracy_pct=100 * mean("execution_accuracy"),
        planning_s=mean("plan_s"),
        wall_s=mean("wall_s"),
        violation_pct=100 * mean("stability_violation"),
        blocks=sum(r["bricks"] for r in rows),
        correct_blocks=sum(r["snapshots"][-1]["literal_poses"] for r in measured),
        connections=sum(r["connections"] for r in rows),
        correct_connections=sum(r["correct_connections"] for r in rows),
        manufactured=sum(r["physical_success"] for r in rows),
        errors=len(rows) - len(measured),
        steps=sum(r["motion"]["steps"] for r in measured),
        physics_s=sum(r["motion"]["simulation_seconds"] for r in measured),
        max_xy_mm=max((s["worst_xy_mm"] for r in measured for s in r["snapshots"]), default=None),
        max_initial_mm=max((r["initial_error_mm"] for r in measured), default=None),
        max_penetration_mm=max((r["motion"]["max_penetration_mm"] for r in measured), default=None),
    )


def compact(row):
    v = {
        k: row.get(k, "")
        for k in (
            "case",
            "bricks",
            "success",
            "execution_accuracy",
            "plan_s",
            "wall_s",
            "stability_violation",
            "correct_connections",
            "connections",
            "physical_success",
            "initial_error_mm",
            "safety_checks",
            "error_type",
            "target_sha256",
            "observation_sha256",
            "command_sha256",
            "trajectory_sha256",
        )
    }
    # Include both samples so a reader can re-derive the two success criteria.
    for prefix, s in zip(("early_", ""), row.get("snapshots", [{}, {}]), strict=True):
        v.update(
            {
                prefix + k: s.get(k, "")
                for k in (
                    "literal_poses",
                    "native_poses",
                    "main_component",
                    "present",
                    "seated",
                    "robot_touch",
                    "worst_xy_mm",
                    "worst_z_mm",
                    "worst_yaw_deg",
                )
            }
        )
    v.update(
        {
            k: row.get("motion", {}).get(k, "")
            for k in (
                "steps",
                "simulation_seconds",
                "max_penetration_mm",
                "held",
                "released",
                "clear_settlement",
            )
        }
    )
    return v


def report(root, output):
    data = records(root)
    table = {f"tier{i}": summary([r for r in data if r["tier"] == i]) for i in range(1, 5)}
    table["overall"] = summary(data)
    for metric in ("success_pct", "accuracy_pct", "planning_s", "wall_s", "violation_pct"):
        assert math.isclose(
            fmean(table[f"tier{t}"][metric] for t in range(1, 5)), table["overall"][metric]
        )
    print("tier      n   wins  success %  accuracy %  plan s   wall s  violation %")
    for k, v in table.items():
        print(
            f"{k:<8} {v['tasks']:3}   {v['solved']:4}   {v['success_pct']:7.2f}     "
            f"{v['accuracy_pct']:7.2f}  {v['planning_s']:6.3f}   {v['wall_s']:6.2f}   {v['violation_pct']:8.3f}"
        )
    output.mkdir(parents=True, exist_ok=False)
    with (output / "tasks.csv").open("x", encoding="utf8", newline="") as f:
        c = csv.DictWriter(f, fieldnames=list(compact(data[0])), lineterminator="\n")
        c.writeheader()
        c.writerows(map(compact, data))
    (output / "summary.json").write_text(
        json.dumps(table, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    report(args.run, args.report)
