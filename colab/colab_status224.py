"""Progress of the 224px run.  Usage: colab exec -s jepa-t4 -f colab\\colab_status224.py"""
import json, os, subprocess, glob
for exp in sorted(glob.glob("/content/work_dir/ijepa_vits_224*")):
    if not os.path.isdir(exp):
        continue
    cfg = json.load(open(f"{exp}/config.json")) if os.path.exists(f"{exp}/config.json") else {}
    rows = [json.loads(l) for l in open(f"{exp}/train_log.jsonl")] if os.path.exists(f"{exp}/train_log.jsonl") else []
    msg = f"{os.path.basename(exp)}: {len(rows)}/{cfg.get('epochs', '?')} epochs"
    if rows:
        r = rows[-1]
        left = (cfg.get("epochs", 0) - len(rows)) * r["seconds"] / 60
        msg += f" | loss {r['loss']:.4f} | target_std {r['target_std']:.3f} | {r['seconds']}s/ep | ~{left:.0f} min left"
    if os.path.exists(f"{exp}/probe_results.json"):
        p = json.load(open(f"{exp}/probe_results.json"))["ijepa_target_encoder"]
        msg += f" | PROBE kNN {p['knn_top1']:.2f} linear {p['linear_top1']:.2f}"
    print(msg)
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
print("procs:", sh("ps aux | grep -E 'pretrain.py|eval_probe.py' | grep -v grep | wc -l"))
print("GPU util, mem used, mem total:", sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"))