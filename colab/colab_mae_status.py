"""Progress of the MAE run. Prints one line starting with TRAINING / PROBING / MAE_DONE / DIED.
Usage: colab exec -s jepa-mae -f colab\\colab_mae_status.py"""
import json, os, subprocess

EXP, LOG = "/content/work_dir/mae_vits", "/content/work_dir/mae.out"
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
rows = [json.loads(l) for l in open(f"{EXP}/train_log.jsonl")] if os.path.exists(f"{EXP}/train_log.jsonl") else []
procs = int(sh("ps aux | grep -E 'pretrain_mae.py|eval_probe.py|run_mae.sh' | grep -v grep | wc -l") or 0)
gpu = sh("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader")

if os.path.exists(f"{EXP}/probe_results.json"):
    p = json.load(open(f"{EXP}/probe_results.json"))
    print("MAE_DONE", json.dumps(p))
elif procs == 0:
    tail = open(LOG, errors="replace").read()[-1500:] if os.path.exists(LOG) else "no log"
    print(f"DIED at {len(rows)}/300\n" + tail.encode("ascii", "replace").decode())
elif len(rows) >= 300:
    print(f"PROBING (training finished) | GPU {gpu}")
else:
    msg = f"TRAINING {len(rows)}/300 epochs"
    if rows:
        r = rows[-1]
        msg += f" | loss {r['loss']:.4f} | {r['seconds']}s/ep | ~{(300 - len(rows)) * r['seconds'] / 60:.0f} min left"
    print(msg + f" | GPU {gpu}")
