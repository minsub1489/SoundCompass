#!/bin/bash
cd "$(dirname "$0")"
rm -rf results/_try; mkdir -p logs
P=${PY:-.venv/Scripts/python}
T=${PY_TF:-$P}  # YAMNet needs a separate TensorFlow env
for dev in cuda cpu; do
  lim=""; [ "$dev" = cpu ] && lim="--limit 200"  # CPU: speed + same-accuracy check on the first 200 scenes
  for m in gcc_phat efficientat_mn04 efficientat_mn10 efficientat_mn40 panns_mobilenetv1 panns_cnn14 ast eat \
           clap_htsat_unfused clap_general yamnet dcase2025_seld spatial_ast dspast; do
    py=$P; [ "$m" = yamnet ] && py=$T
    echo "=== $m $dev $(date +%T)"
    timeout 5400 $py evaluate.py $m --device $dev $lim > logs/${m}_${dev}.log 2>&1
    grep -E "ms/chunk|^\| all|Error" logs/${m}_${dev}.log | head -3
  done
done
