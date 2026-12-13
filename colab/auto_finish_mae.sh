#!/bin/bash
# Poll the MAE run every 2 min; when training + probe are done, download results and stop the VM right away.
export PYTHONIOENCODING=utf-8 MSYS_NO_PATHCONV=1
C=/c/Users/akhil/.local/bin/colab.exe
cd /c/Users/akhil/Desktop/JEPA
fails=0
while true; do
  s=$(timeout 180 $C exec -s jepa-mae -f colab/colab_mae_status.py 2>&1 | grep -E '^(TRAINING|PROBING|MAE_DONE|DIED)' | tail -1)
  echo "$(date +%H:%M) ${s:-no-answer}"
  [ -z "$s" ] && fails=$((fails+1)) || fails=0
  [ $fails -ge 6 ] && { echo "VM NOT RESPONDING"; exit 1; }
  case "$s" in MAE_DONE*) break;; DIED*) echo "TRAINING DIED - VM left running for inspection"; exit 1;; esac
  sleep 120
done
L=work_dir/mae_vits; mkdir -p $L/checkpoint_299
for f in probe_results.json config.json train_log.jsonl checkpoint_299/model.safetensors; do
  for k in 1 2 3 4 5; do timeout 900 $C download -s jepa-mae /content/work_dir/mae_vits/$f "$L/$f" && [ -s "$L/$f" ] && break; sleep 15; done
done
timeout 300 $C download -s jepa-mae /content/work_dir/mae.out "$L/train_output.log"
sz=$(stat -c %s $L/checkpoint_299/model.safetensors 2>/dev/null || echo 0)
cat $L/probe_results.json; echo; echo "model size: $sz"
if [ -s $L/probe_results.json ] && [ "$sz" -gt 50000000 ]; then
  $C stop -s jepa-mae; $C sessions; echo ALL_DONE
else
  echo "DOWNLOAD INCOMPLETE - stopping VM anyway in 20 min unless fixed"; sleep 1200; $C stop -s jepa-mae; $C sessions
fi
