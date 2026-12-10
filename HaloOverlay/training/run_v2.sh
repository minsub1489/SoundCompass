#!/bin/bash
# Re-evaluation with the fixed test environment: retrain heads, then every adapter on four test sets + PUBG (GPU).
cd "$(dirname "$0")"
P=.venv/Scripts/python
for b in efficientat_mn10 clap_general; do $P train_head.py $b 2>&1 | grep -E "best val|Error"; done
ADAPTERS="gcc_phat efficientat_mn04 efficientat_mn10 efficientat_mn40 panns_mobilenetv1 panns_cnn14 ast eat clap_htsat_unfused clap_general
 dcase2025_seld spatial_ast dspast pseldnets_maccdoa_htsat pseldnets_maccdoa_cnn14conformer pseldnets_maccdoa_passt pseldnets_einv2_htsat
 pseldnets_einv2_htsat_agg pseldnets_accdoa_htsat einseld_einv2 head_efficientat_mn10 head_clap_general"
for set in data_test2_binaural data_test2_sadie data_test2_pan data real_game/pubg_bgg; do
  tag=$(basename $set)
  for m in $ADAPTERS; do
    out=results_v2/$tag/${m}_cuda
    [ -f $out/speed.json ] && continue
    $P evaluate.py $m --device cuda --data $set --out $out > results_v2/log_${tag}_$m.txt 2>&1 || echo "FAIL $tag $m"
  done
  echo "done $tag $(date +%T)"
done
