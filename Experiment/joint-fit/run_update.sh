#!/usr/bin/env bash
# V2: use an empty new directory. Pass 0 0 to schedule both workers on one GPU.
set -eu
root=${1:?Specify a new output directory}
mkdir "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
here=Experiment/joint-fit
fit() {
    echo "$(date +%T) $1 on GPU $CUDA_VISIBLE_DEVICES"
    "$py" -u "$here/update.py" "$root" "$1" --seed "$2" >"$root/$1.log" 2>&1
}
(
    export CUDA_VISIBLE_DEVICES=${2:-0}
    fit main 45100121
    fit high 45301020
    fit g50 45500042
    fit gV1 45703001
    fit absorption 45912012
    fit thick 46200007
    for i in 0 2 4 6; do fit "cv$i" "$((51000001 + i*100000))"; done
) &
a=$!
(
    export CUDA_VISIBLE_DEVICES=${3:-1}
    fit low 45234112
    fit flat 45410029
    fit g75 45612102
    fit unregularized 45839830
    fit locked 46100007
    for i in 1 3 5 7 8; do fit "cv$i" "$((51000001 + i*100000))"; done
) &
b=$!
wait "$a"; wait "$b"
CUDA_VISIBLE_DEVICES=${2:-0} "$py" -u "$here/reassess.py" "$root" --jacobian >"$root/svd.log" 2>&1 &
c=$!
CUDA_VISIBLE_DEVICES=${3:-1} "$py" -u "$here/reassess.py" "$root" >"$root/validation.log" 2>&1
wait "$c"
"$py" "$here/report.py" "$root"
"$py" "$here/uncertainty_plot.py" "$root"
"$py" "$here/update_summary.py" "$root"
