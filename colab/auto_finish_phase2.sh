#!/bin/bash
# Wait for phase 2 on Colab, download results, stop the VM only if the downloads succeeded.
export PYTHONIOENCODING=utf-8 MSYS_NO_PATHCONV=1
C=/c/Users/akhil/.local/bin/colab.exe
cd /c/Users/akhil/Desktop/JEPA
while true; do
  s=$($C exec -s jepa-t4 -f 'colab\colab_phase2_status.py' 2>&1)
  echo "$(date +%H:%M) $(echo "$s" | grep -E '^(finetune|MAE)' | tr '\n' ' ')"
  echo "$s" | grep -qx DONE && break
  if echo "$s" | grep -qx STOPPED; then echo "PIPELINE STOPPED - check phase2.out"; echo "$s"; exit 1; fi
  sleep 300
done
echo "$s"
L=work_dir
mkdir -p $L/finetune/ijepa $L/finetune/random $L/finetune/mae $L/mae_vits_t4/checkpoint_299
for f in finetune/ijepa/result.json finetune/ijepa/log.jsonl finetune/random/result.json finetune/random/log.jsonl \
         finetune/mae/result.json finetune/mae/log.jsonl mae_vits_t4/config.json mae_vits_t4/train_log.jsonl \
         mae_vits_t4/probe_results.json mae_vits_t4/checkpoint_299/model.safetensors phase2.out; do
  for k in 1 2 3 4; do $C download -s jepa-t4 /content/work_dir/$f "$L/$f" && [ -s "$L/$f" ] && break; sleep 10; done
done
ok=1
for f in finetune/ijepa/result.json finetune/random/result.json finetune/mae/result.json mae_vits_t4/probe_results.json; do
  [ -s "$L/$f" ] || { echo "MISSING $f"; ok=0; }
done
sz=$(stat -c %s $L/mae_vits_t4/checkpoint_299/model.safetensors 2>/dev/null || echo 0)
echo "MAE encoder size: $sz"
[ "$sz" -gt 50000000 ] || { echo "MAE weights missing"; ok=0; }
if [ $ok = 1 ]; then $C stop -s jepa-t4; $C sessions; echo ALL_DONE; else echo "DOWNLOAD INCOMPLETE - VM left running"; fi
