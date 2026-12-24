#!/usr/bin/env bash
# From the repository root: bash Experiment/joint-fit/run_suite.sh outputs/<fresh-dir> [GPU0] [GPU1]
set -eu
out=${1:?Specify a new output directory}
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
here=Experiment/joint-fit
fit() {
    local name=$1; shift
    echo "$(date +%T) Fit $name on GPU $CUDA_VISIBLE_DEVICES"
    "$py" -u "$here/fit.py" --steps 32 --output "$out/$name" "$@" >"$out/$name.log" 2>&1
}
(
    export CUDA_VISIBLE_DEVICES=${2:-0}
    fit main
    fit flat --start flat --seed 2468952
    fit g50 --fixed-g --seed 7423956
    fit g75 --fixed-g --g .75 --seed 9069518
    fit g85 --fixed-g --g .85 --seed 5123983
) &
a=$!
(
    export CUDA_VISIBLE_DEVICES=${3:-1}
    fit low --start low --seed 1253671
    fit high --start high --seed 6459081
    fit unregularized --alpha 0 --seed 3239393
    fit g65 --fixed-g --g .65 --seed 4020202
    fit holdout --seed 8253423 --holdout '30层蓝+足够厚白' '30层红+足够厚白' '30层黄+足够厚白' \
        '45层白下面空' '45层白下面反' '纯蓝 110层空' '纯蓝 110层反' '100层 半蓝半白'
) &
b=$!
wait "$a"; wait "$b"
echo "$(date +%T) Independent validation and Jacobians"
CUDA_VISIBLE_DEVICES=${2:-0} "$py" -u "$here/evaluate.py" "$out" --jacobian >"$out/svd.log" 2>&1 &
c=$!
CUDA_VISIBLE_DEVICES=${3:-1} "$py" -u "$here/evaluate.py" "$out" >"$out/evaluate.log" 2>&1
"$py" "$here/report.py" "$out"
wait "$c"
"$py" "$here/uncertainty_plot.py" "$out"
echo "$(date +%T) Done: $out"
