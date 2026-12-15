#!/usr/bin/env bash
# Reproduce the single rollout or inspect its saved artifacts. No score is uploaded.
set -euo pipefail
umask 077
if (( $# < 2 )); then
    printf '%s\n' 'Usage: bash run.sh setup|check|run|resume|report|render /absolute/work/directory [case]'
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
action=$1
[[ "$2" = /* && "$2" != / ]] || { echo 'Choose an absolute working directory'; exit 2; }
mkdir -p "$2"
work=$(cd -- "$2" && pwd -P)
[[ "$work" != / && "$work" != "$here" ]]
cd "$work"
py="$work/venv/bin/python"
robot=c008edecdee8753ce5b63eecdea647f35759d158
catalog=589b3b930a290e479adf0c2ab0d100e2c96cb915
repo() {
    local name=$1 rev=$2
    if [[ ! -d "$name" ]]; then
        git init -q "$name"
        git -C "$name" remote add origin "https://github.com/WorkBenchMark/$name.git"
        git -C "$name" fetch --depth=1 --no-tags origin "$rev"
        git -C "$name" checkout --detach -q FETCH_HEAD
    fi
    test "$(git -C "$name" rev-parse HEAD)" = "$rev"
    test -z "$(git -C "$name" status --porcelain)"
}
if [[ "$action" = setup ]]; then
    repo dataset "$catalog"
    repo robot "$robot"
    if [[ -e venv ]]; then echo "Use a fresh work directory (venv exists)."; exit 1; fi
    uv venv --python 3.11.15 venv
    uv pip sync --strict --require-hashes --only-binary :all: --python "$py" "$here/linux-cp311.txt"
    uv pip check --python "$py"
fi
export PYTHONPATH="$work/robot/src/mj_bridge:$here"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" MESA_SHADER_CACHE_DIR="$work/shader"
# Reject a mismatched judge or controller before any task is opened for scoring.
"$py" -B - "$here" <<'PY'
import json
from pathlib import Path
import sys
from evaluate import verify, ROBOT, CATALOG
freeze=json.loads((Path(sys.argv[1])/"frozen.json").read_bytes())
assert sys.version_info[:3] == (3,11,15)
assert (ROBOT,CATALOG)==(freeze["robot"],freeze["data"])
assert verify(Path("dataset").resolve())==freeze["source_sha256"]
print("Source and benchmark pins OK")
PY
case "$action" in
    setup) ;;
    check)
        "$py" -B "$here/test_protocol.py" -v
        tmp=$(mktemp -d "$work/test-XXXXXX")
        "$py" -B "$here/check_catalog.py" dataset "$tmp/inputs.json"
        "$py" -B - "$tmp/inputs.json" <<'PY'
import json,sys
from pathlib import Path
groups=json.loads(Path(sys.argv[1]).read_bytes())
assert [len(groups[str(i)]) for i in range(1,5)]==[100]*4
all_rows=[row for group in groups.values() for row in group]
assert all(r["targets_match"] and not r["findings"] and r["layout"]=="accepted" for r in all_rows)
assert sum(r["bricks"] for r in all_rows)==2009
print("400 tasks and 2009 parts checked")
PY
        ;;
    run)
        "$py" -B -u "$here/evaluate.py" dataset official
        ;;
    resume)
        "$py" -B -u "$here/evaluate.py" dataset official --resume
        ;;
    report)
        "$py" -B "$here/report.py" official report
        "$py" -B "$here/audit_traces.py" official dataset report/traces.json
        "$py" -I -B "$here/check_table.py" report
        ;;
    render)
        [[ "$#" = 3 && "$3" =~ ^t[1-4]-[0-9]{3}$ ]]
        "$py" -B "$here/replay.py" official "$3" "$3.mp4" --mode sequence --studio --stride 4
        ;;
    *) echo "Unknown action $action"; exit 2 ;;
esac
