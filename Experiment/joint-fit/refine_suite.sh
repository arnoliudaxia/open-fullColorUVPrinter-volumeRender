#!/usr/bin/env bash
# Re-open the near-zero scattering direction of K and jointly refine every solution.
set -eu
src=${1:?Specify input suite}
out=${2:?Specify a new output directory}
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
here=Experiment/joint-fit
refine() {
    local label=$1 seed=$2;shift 2
    echo "$(date +%T) Refine $label on GPU $CUDA_VISIBLE_DEVICES"
    "$py" -u "$here/fit.py" --restart "$src/$label/state.npz" --output "$out/$label" --seed "$seed" \
        --steps 9 --paths 16384 "$@" >"$out/$label.log" 2>&1
}
(
    export CUDA_VISIBLE_DEVICES=${3:-0}
    refine main 35000001
    refine flat 35100001
    refine g50 35200001 --fixed-g
    refine g75 35300001 --fixed-g
    refine g85 35400001 --fixed-g
) &
a=$!
(
    export CUDA_VISIBLE_DEVICES=${4:-1}
    refine low 35500001
    refine high 35600001
    refine unregularized 35700001 --alpha 0
    refine g65 35800001 --fixed-g
    refine holdout 35900001 --holdout '30层蓝+足够厚白' '30层红+足够厚白' '30层黄+足够厚白' \
        '45层白下面空' '45层白下面反' '纯蓝 110层空' '纯蓝 110层反' '100层 半蓝半白'
) &
b=$!
wait "$a"; wait "$b"
echo "$(date +%T) Independent validation and Jacobians"
CUDA_VISIBLE_DEVICES=${3:-0} "$py" -u "$here/evaluate.py" "$out" --jacobian >"$out/svd.log" 2>&1 &
c=$!
CUDA_VISIBLE_DEVICES=${4:-1} "$py" -u "$here/evaluate.py" "$out" >"$out/evaluate.log" 2>&1
"$py" "$here/report.py" "$out"
wait "$c"
"$py" "$here/uncertainty_plot.py" "$out"
echo "$(date +%T) Done: $out"
