# RGB-D gantry for WorkBenchMark

A custom MuJoCo workcell for the [400-task simulation track](https://workbenchmark.github.io/). One overhead image determines a complete pick-and-press sequence. Four motorized jaws grip the central studs of each brick. The simulated arm moves in X, Y, Z and yaw.

[Verify the numbers](#verify-the-submitted-numbers) · [Run the evaluation](#run-the-evaluation) · [Inspect an episode](#inspect-an-episode) · [Scoring](#scoring) · [Frozen settings](frozen.json)

## Verify the submitted numbers

From this directory, the first two commands check the archived metrics without installing MuJoCo.

```bash
sha256sum --check SHA256SUMS
python3 -I -B check_table.py results
```

**One evaluation on all 400 tasks** on an AMD Ryzen 7 9700X under WSL2, Ubuntu 24.04, Python 3.11.15, MuJoCo 3.11.0, Mesa 25.2.8 with llvmpipe. There was one low-priority worker with single-threaded numerical libraries and software rendering on a shared desktop. Each case ran once, including the failures. All times are elapsed seconds on that machine.

| Tier | Assembled | Success (%) | Accuracy (%) | Plan (s) | Wall (s) | Violation (%) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 100/100 | 100.00 | 100.00 | 0.250 | 4.13 | 0.000 |
| 2 | 98/100 | 98.00 | 99.00 | 0.249 | 7.20 | 1.000 |
| 3 | 94/100 | 94.00 | 100.00 | 0.352 | 30.85 | 0.000 |
| 4 | 81/100 | 81.00 | 95.09 | 0.500 | 58.83 | 0.182 |
| **Overall** | **373/400** | **93.25** | **98.52** | **0.338** | **25.25** | **0.295** |

[Task results](results/tasks.csv) include both settlement checks, grip, release and contact tests, timings, and SHA-256 digests. Fields starting with `early_` describe the 0.5 s check. The other pose fields describe 1.0 s. [Trace statistics](results/traces.json) include sampled motion, gripper offsets, drift and trace hashes. [Summary](results/summary.json) contains the unrounded means and diagnostic counts. The small verifier re-derives success from the recorded measurements and checks the counts and averages. Complete physics, images and trajectories require rerunning the evaluator below.

All 27 failures are included. One scene fails inventory detection, five exceed the penetration cap, eleven further assemblies lack the required support or connectivity, and ten miss the catalog height tolerance. The 399 motion records contain 903,138 frames. Of the five penetration failures, `t4-066` also fails release and `t4-092` loses the grasp. The latter accounts for the large gripper offsets and peak speed in the full trace summary. Across successful tasks, maximum sampled horizontal and vertical carry offsets are 0.256 and 0.382 mm, respectively. Trace tests serve as consistency checks on claimed successes.

The pitch diagnostic gives 383/400 with the same motor commands and checks. Only the **literal** score is used for submission.

## Run the evaluation

Use Linux x86-64 with Git, Bash, uv, Mesa EGL and a software OpenGL driver. The reference setup uses Ubuntu 24.04, uv 0.11.28, Python 3.11.15, MuJoCo 3.11.0 and llvmpipe. The optional movie command uses FFmpeg with libx264. On Ubuntu the graphics libraries include `libegl1`, `libegl-mesa0`, `libgl1` and `libgl1-mesa-dri`. The CPU path works without CUDA.

From the directory containing this file, set a fresh work directory **outside the checkout**. Preserve LF line endings. Setup fetches the [task repository](https://github.com/WorkBenchMark/dataset/tree/589b3b930a290e479adf0c2ab0d100e2c96cb915) and [robot repository](https://github.com/WorkBenchMark/robot/tree/c008edecdee8753ce5b63eecdea647f35759d158) at fixed commits, then installs the hashed wheel set in [linux-cp311.txt](linux-cp311.txt). It checks eight evaluation source hashes before opening any trial.

```bash
work="$HOME/wbm-gantry-run"
bash run.sh setup "$work"
bash run.sh check "$work"
bash run.sh run "$work"
bash run.sh report "$work"
```

The check runs six tests and verifies all 400 goal files against the evaluator setup, covering 2,009 bricks. The full run takes hours on one CPU worker. The runner fixes thread counts and uses the four tiers in order. There is one attempt per task. A started case without a complete result blocks resumption. To continue a run interrupted **between** tasks with an identical environment, use `bash run.sh resume "$work"`. A complete run is sealed. Use a separate work directory for a new experiment.

The report checks the raw records before computing per-tier and overall means. Read `$work/report/summary.json`, `tasks.csv` and `traces.json`. The offline trace check compares target poses, transport and settling with saved states. Contact peaks come from the 2 kHz simulation. The 100 Hz trace can miss a short peak.

## Inspect an episode

```bash
bash run.sh render "$work" t1-001
```

This writes `$work/t1-001.mp4` from the saved state trajectory. The moving camera and studio lighting are for playback. The controller only sees the calibrated overhead view taken before the first motion. Only episodes with a trajectory can be rendered.

## Workcell and controller

The [benchmark paper](https://arxiv.org/html/2606.19358) describes the workcell constraints in Section 3. This implementation uses two covered 24 × 24 feed plates and one studded 24 × 24 assembly plate within a 1 m × 1 m × 2 m envelope. The feed covers preserve the continuous recorded part positions and angles. The [scene builder](workcell.py) uses the robot repository's hollow colliders and plastic contacts. This is a custom gantry evaluation. Results describe this simulated mechanism, camera calibration and contact model. They do not establish Panda, LIBERO or physical hardware performance.

1. The evaluator initializes the scene from the recorded layout. [A separate Python process](rpc.py) receives the target types, colours, positions and rotations without names, a 1728 × 896 RGB-D image and camera calibration. Only the evaluator reads the setup files.
2. [Perception](controller.py) groups connected depth regions and stud peaks. Colour, stud count and the distribution of stud centres identify each part and its orientation. Minimum-cost assignment pairs detections with goals before motion. Bricks with the same shape and colour are interchangeable. Each measured start must match a distinct physical brick within 1 mm. This pairing stays fixed throughout execution.
3. The planner places lower parts first. It prefers broad supported targets and shorter travel. A quintic trajectory with velocity and acceleration feedforward drives the motors. It generates all commands before seeing any motion. No pose updates, welds, snapping or direct brick manipulation are used.
4. [The simulator](trial.py) locks the detection-to-body correspondence before motion for scoring and contact logging. It disables sleeping on the active brick, permits natural sleep after a verified transfer and release, and sets all trees to stay awake for the final second. Every task runs as one continuous trajectory with a 0.5 ms timestep.

## Scoring

[The scorer](judge.py) and [report checks](report.py) document the interpretation used for the custom workcell. Each task contributes one observation. Each tier contains 100 tasks. Overall values are the arithmetic means of the four tier means.

| Metric | Definition |
|---|---|
| Success | All assigned bricks must pass the upstream plastic pose scorer at **both** 0.5 and 1.0 seconds after retreat. The assembly must be supported, connected and clear of the robot. Transfer checks require at least two jaws in contact at the sampled lift, carry and lowering steps, verified release and no penetration above 0.5 mm across the rollout. |
| Execution accuracy | Fraction of required brick-to-brick connections in contact and geometrically correct at both settlement checks. This is averaged per task. |
| Stability violation | At the last check, the fraction of parts on the assembly plate outside the largest component connected by target contacts. An empty plate scores 100% violation. |
| Planning time | Elapsed seconds from camera setup through perception and construction of all motor commands. |
| Wall time | Elapsed seconds from building the individual model to the final checks, including planning, simulation and settling. Environment installation, process startup, file compression and playback are excluded. |

A seated brick requires contact, a height error below 0.4 mm relative to the physical layer and mean upward support force over the final 50 ms of each check of at least 80% of its weight. Exceptions count as failures with zero accuracy, full stability violation and elapsed times through failure.

The pinned catalog uses a **19.1 mm** target increment. The physical stack uses **19.2 mm** layers. The primary pose check uses the literal catalog positions. The separate `physical_success` column shows the effect of using manufactured layer heights. It is excluded from the primary score. Different grading implementations, hardware, CPU load and renderer versions may affect comparisons.

Development used constructed layouts including bridges, walls and an unsupported staircase. Public task specifications and setup data were inspected to check units, alignment and input validity. No task-specific command sequences or setup poses are embedded in the controller. The evaluation tests these public layouts with an ideal calibrated camera. Sensor noise and generalization to other workcells remain untested.
