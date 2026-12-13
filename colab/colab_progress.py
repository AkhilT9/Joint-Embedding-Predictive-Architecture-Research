r"""
One-screen training progress for the Colab run.
Usage (from the JEPA folder):   colab exec -s jepa-t4 -f colab\colab_progress.py
"""
import json, os, re, subprocess, datetime

EXP = "/content/work_dir/ijepa_vits_t4"
OUT = "/content/work_dir/ijepa_vits_t4.out"

cfg = json.load(open(f"{EXP}/config.json"))
total = cfg["epochs"]
rows = [json.loads(l) for l in open(f"{EXP}/train_log.jsonl")] if os.path.exists(f"{EXP}/train_log.jsonl") else []
done = len(rows)

# progress inside the current epoch, from the last tqdm line
cur_frac, cur_txt = 0.0, ""
if os.path.exists(OUT):
    tail = open(OUT, errors="ignore").read()[-4000:].replace("\r", "\n")
    m = re.findall(r"(\d+)/(\d+) \[", tail)
    if m:
        a, b = map(int, m[-1])
        if a < b:
            cur_frac, cur_txt = a / b, f"  (epoch {done}: batch {a}/{b})"

running = int(subprocess.run("ps aux | grep pretrain.py | grep -v grep | wc -l", shell=True,
                             capture_output=True, text=True).stdout.strip() or 0) > 0
gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()

progress = (done + cur_frac) / total
width = 40
bar = "#" * int(progress * width) + "-" * (width - int(progress * width))

recent = [r["seconds"] for r in rows[-10:]] or [0]
sec_per_epoch = sorted(recent)[len(recent) // 2]                 # median of last 10 epochs
remaining = (total - done - cur_frac) * sec_per_epoch
eta = datetime.datetime.now() + datetime.timedelta(seconds=remaining)

print(f"\n  I-JEPA training  [{bar}] {100 * progress:5.1f}%")
print(f"  epochs   : {done} / {total} done{cur_txt}")
print(f"  speed    : {sec_per_epoch:.0f} s/epoch (median of last 10)")
print(f"  remaining: {int(remaining // 3600)}h {int(remaining % 3600 // 60)}m"
      f"   -> finishes ~{eta:%H:%M} (VM clock, UTC)")
if rows:
    first, last = rows[0], rows[-1]
    print(f"  loss     : {first['loss']:.4f} -> {last['loss']:.4f}")
    print(f"  target_std: {last['target_std']:.4f}   (collapse if -> 0)")
    print(f"  lr {last['lr']:.2e} | wd {last['wd']:.3f} | ema {last['ema']:.5f}")
ckpts = sorted([d for d in os.listdir(EXP) if d.startswith("checkpoint_")], key=lambda d: int(d.split("_")[-1]))
print(f"  checkpoints on VM: {', '.join(ckpts) or 'none yet'}")
print(f"  GPU (util, mem used, mem total): {gpu}")
print(f"  status   : {'RUNNING' if running else ('FINISHED' if done >= total else 'STOPPED (not running!)')}\n")
