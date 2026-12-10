#!/bin/bash
# Class-change pipeline (now 16 classes: Throwable split, Impact kept): manifest -> CLAP check -> manifest -> render -> heads + evaluation.
# Earlier results: results_v2_14cls/ (14 classes), results_v3_17cls/ (17 classes, Impact split).
set -e
cd "$(dirname "$0")"
P=.venv/Scripts/python
rm -f train_sfx/clap_flags.csv               # ranks from an older class list no longer apply
$P collect_sfx.py manifest | tail -3
$P clap_flags.py | tail -22                  # ranks under the current class list
$P collect_sfx.py manifest | tail -22
rm -rf data_train data_val data_test2_* features
$P gen_scenes.py --catalog train --seed 2001 --n 6000 --jobs 20 --out data_train 2>&1 | grep -v downmixed | tail -1
$P gen_scenes.py --catalog val --seed 3001 --n 1200 --jobs 20 --out data_val 2>&1 | grep -v downmixed | tail -1
for L in binaural sadie pan; do   # 960 = 5 rounds of 16 classes x 3 conditions x 4 acoustics
  $P gen_scenes.py --catalog test2 --layout $L --seed 4001 --n 960 --jobs 20 --out data_test2_$L 2>&1 | grep -v downmixed | tail -1
done
[ -d results_v2 ] && [ ! -d results_v3_17cls ] && mv results_v2 results_v3_17cls
mkdir -p results_v2
set +e
./run_v2.sh
