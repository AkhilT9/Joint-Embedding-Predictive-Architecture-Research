#!/bin/bash
# Wait for the 224px run + probe, download results, stop the VM right away.
export PYTHONIOENCODING=utf-8 MSYS_NO_PATHCONV=1
C=/c/Users/akhil/.local/bin/colab.exe
cd /c/Users/akhil/Desktop/JEPA
fails=0
while true; do
  s=$(timeout 180 $C exec -s jepa-t4 -f colab/colab_final224.py 2>&1 | grep -E 'WAITING|EVAL|DIED' | tail -1)
  echo "$(date +%H:%M) ${s:-no-answer}"
  [ -z "$s" ] && fails=$((fails+1)) || fails=0
  [ $fails -ge 6 ] && { echo "VM NOT RESPONDING"; exit 1; }
  case "$s" in EVAL_DONE*) break;; TRAINING_DIED*) echo "TRAINING DIED - VM left running"; exit 1;; esac
  sleep 120
done
L=work_dir/ijepa_vits_224; mkdir -p $L/checkpoint_59
for f in probe_results.json config.json train_log.jsonl checkpoint_59/model.safetensors; do
  for k in 1 2 3 4 5; do timeout 900 $C download -s jepa-t4 /content/work_dir/ijepa_vits_224/$f "$L/$f" && [ -s "$L/$f" ] && break; sleep 15; done
done
timeout 300 $C download -s jepa-t4 /content/work_dir/final224.out "$L/probe_output.log"
sz=$(stat -c %s $L/checkpoint_59/model.safetensors 2>/dev/null || echo 0)
cat $L/probe_results.json; echo "model size: $sz"
if [ -s $L/probe_results.json ] && [ "$sz" -gt 150000000 ]; then
  $C stop -s jepa-t4; $C sessions; echo ALL_DONE
else
  echo "DOWNLOAD INCOMPLETE - stopping VM anyway in 20 min unless fixed"; sleep 1200; $C stop -s jepa-t4; $C sessions
fi
