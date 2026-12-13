"""Progress of the I-JEPA fine-tune. Prints one line starting with TRAINING / FT_DONE / DIED.
Usage: colab exec -s jepa-ft -f colab\\colab_ft_status.py"""
import json, os, subprocess

OUT, LOG = "/content/work_dir/finetune/ijepa", "/content/work_dir/ft.out"
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
rows = [json.loads(l) for l in open(f"{OUT}/log.jsonl")] if os.path.exists(f"{OUT}/log.jsonl") else []
procs = int(sh("ps aux | grep -E 'finetune.py|run_ft.sh' | grep -v grep | wc -l") or 0)
gpu = sh("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader")

if os.path.exists(f"{OUT}/result.json"):
    print("FT_DONE", open(f"{OUT}/result.json").read().replace("\n", " "))
elif procs == 0:
    tail = open(LOG, errors="replace").read()[-1500:] if os.path.exists(LOG) else "no log"
    print(f"DIED at {len(rows)}/50\n" + tail.encode("ascii", "replace").decode())
else:
    msg = f"TRAINING {len(rows)}/50 epochs"
    if rows:
        r = rows[-1]
        msg += (f" | val acc {r['val_top1']:.1f}% | loss {r['train_loss']:.3f} | {r['seconds']}s/ep"
                f" | ~{(50 - len(rows)) * r['seconds'] / 60:.0f} min left")
    print(msg + f" | GPU {gpu}")
