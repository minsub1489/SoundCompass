#!/bin/bash
# Record each collection map: UE ground truth (record.py) + 8-channel loopback, then close UE.
# Usage: bash collect.sh <split> <seconds>   (the default output must be the 7.1 device)
set -u
ROOT=$(cd "$(dirname "$0")/../../../../.." && pwd)
UE=${UE_EDITOR:-"/c/Program Files/Epic Games/UE_5.8/Engine/Binaries/Win64/UnrealEditor.exe"}
SPLIT=$1; SECS=$2
CAP=${SPLIT^}
OUT=$ROOT/HaloOverlay/training/diagnosis/surround71/collect_$SPLIT
PY=$ROOT/HaloOverlay/analyzer/.venv/Scripts/python.exe
mkdir -p "$OUT"
"$PY" -u "$ROOT/HaloOverlay/tools/record.py" --port 47801 --out "$OUT/session.jsonl" &
REC=$!
MSYS_NO_PATHCONV=1 "$UE" "$(cygpath -w "$ROOT/Game/SoundCompass.uproject")" \
  /Game/Scratch/Lvl_Collect_$CAP -game -windowed -ResX=960 -ResY=540 -nosplash "-ini:Engine:[Audio]:UnfocusedVolumeMultiplier=1.0" \
  "-ExecCmds=SoundCompass.ExternalOverlay 1,SoundCompass.ExternalOverlayPorts 47801" -log -abslog="$(cygpath -w "$OUT/ue.log")" &
UE_PID=$!
until grep -q "LoadMap Load map complete" "$OUT/ue.log" 2>/dev/null; do sleep 1; done
"$PY" -u "$(dirname "$0")/record_loopback.py" "$OUT/loopback.wav" "$SECS" PCM_16
kill $UE_PID 2>/dev/null
kill $REC 2>/dev/null
wait 2>/dev/null
echo "COLLECT_DONE $SPLIT ue_frames=$(grep -c '"src": "ue"' "$OUT/session.jsonl")"
