"""Developer-only tests use independent fixtures. No evaluation layouts are read."""

import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
from mj_bridge.perception import capture_frame

from calibration import HEIGHT, WIDTH
from dev import fixture
from evaluate import evaluate_one
from judge import bodies, forces, main_component, match, measure, requested, score
from rpc import Worker
from trial import clean_task, digest
from workcell import build, setup


class TestProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = Worker()
        cls.directory = tempfile.TemporaryDirectory()
        out = Path(cls.directory.name)
        for part in ("items", "replays"):
            (out / part).mkdir()
        cls.parts, cls.goals = fixture("arch")
        sample = dict(case="arch", bricks=3, connections=2)
        cls.outcome = evaluate_one(sample, cls.parts, cls.goals, cls.w, out)
        assert cls.outcome["success"], cls.outcome
        assert json.loads((out / "items" / "arch.json").read_bytes())["success"]
        with np.load(out / "replays" / "arch.npz", allow_pickle=False) as replay:
            xml = str(replay["xml"])
            assert digest(xml.encode()) == cls.outcome["xml_sha256"]
            assert digest(replay["q"].tobytes()) == cls.outcome["trajectory_sha256"]
            m = mujoco.MjModel.from_xml_string(xml)
            cls.m = m
            cls.ids = bodies(m, list(replay["assignment"]))
            cls.last = replay["q"][-1].copy()

    @classmethod
    def tearDownClass(cls):
        cls.w.close()
        cls.directory.cleanup()

    def state(self):
        d = mujoco.MjData(self.m)
        d.qpos[:] = self.last
        d.ctrl[:] = self.last[-8:]
        self.m.tree_sleep_policy[:] = mujoco.mjtSleepPolicy.mjSLEEP_NEVER
        history = []
        for _ in range(100):
            mujoco.mj_step(self.m, d)
            history.append(forces(self.m, d, self.ids)[1])
        mujoco.mj_forward(self.m, d)
        return d, history

    def test_physics(self):
        m = self.m
        self.assertEqual((m.nu, m.nq, m.neq, m.ntendon), (8, 3 * 7 + 8, 0, 0))
        for i in self.ids:
            self.assertEqual(m.jnt_type[m.body_jntadr[i]], mujoco.mjtJoint.mjJNT_FREE)
        self.assertTrue(self.outcome["physical_success"])
        self.assertTrue(self.outcome["safety_checks"])
        self.assertEqual(self.outcome["execution_accuracy"], 1)
        self.assertEqual(self.outcome["stability_violation"], 0)
        self.assertEqual(len(self.outcome["motion"]["checks"]), 3)

    def test_failed_motion(self):
        r = self.outcome
        for field, value in (
            ("released", False),
            ("held", False),
            ("clear_settlement", False),
            ("max_penetration_mm", 0.51),
        ):
            motion = {**r["motion"], field: value}
            self.assertFalse(score(*r["snapshots"], motion)["success"])

    def test_load(self):
        d, h = self.state()
        self.assertTrue(measure(self.m, d, self.goals, self.ids, h)["success"])
        unsupported = measure(self.m, d, self.goals, self.ids, [{}] * len(h))
        self.assertFalse(unsupported["success"])
        self.assertEqual(unsupported["seated"], 0)

    def test_pose(self):
        d, h = self.state()
        for coord, offset in ((0, 0.0011), (1, -0.0011), (2, 0.0006)):
            bad = deepcopy(self.goals)
            bad[0]["pos"][coord] += offset
            self.assertFalse(measure(self.m, d, bad, self.ids, h)["success"])
        # Corrupt the sampled quaternion of a test copy. No further dynamics.
        d.xquat[self.ids[1]] = [math.cos(0.04), math.sin(0.04), 0.0, 0.0]
        self.assertFalse(measure(self.m, d, self.goals, self.ids, h)["success"])

    def test_disconnected(self):
        _, g = fixture("stair")
        es, _, _ = requested(g)
        self.assertEqual(len(main_component(range(len(g)), es)), 8)
        self.assertEqual(len(g), 10)

    def test_perception(self):
        task = clean_task(self.goals)
        m, d = setup(build("test", self.parts), len(task))
        with mujoco.Renderer(m, height=HEIGHT, width=WIDTH, max_geom=m.ngeom + 20) as render:
            frame = capture_frame(m, d, render)
        self.assertEqual(set(task[0]), {"pos", "rotation", "type", "color"})
        plan = self.w(task, frame)
        assoc, error = match(self.parts, self.goals, plan)
        self.assertLess(error, 0.0001)
        self.assertEqual(len(set(assoc)), 3)
        with self.assertRaises(ValueError):
            self.w(task, (frame[0], np.zeros_like(frame[1]), *frame[2:]))
        with self.assertRaises(ValueError):
            self.w(task, (np.zeros_like(frame[0]), *frame[1:]))
        with self.assertRaises(ValueError):
            match(self.parts, self.goals, plan[:-1])
        shifted = deepcopy(self.parts)
        shifted[0]["target"]["position"][0] += 0.003
        with self.assertRaises(ValueError):
            match(shifted, self.goals, plan)


if __name__ == "__main__":
    unittest.main()
