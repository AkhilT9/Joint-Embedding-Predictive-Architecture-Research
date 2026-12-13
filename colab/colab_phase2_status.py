"""Phase-2 progress.  Usage: colab exec -s jepa-t4 -f colab\\colab_phase2_status.py"""
import json, os, subprocess
W = "/content/work_dir"
for init in ("ijepa", "random", "mae"):
    log = f"{W}/finetune/{init}/log.jsonl"
    res = f"{W}/finetune/{init}/result.json"
    if os.path.exists(res):
        r = json.load(open(res)); print(f"finetune {init:<6}: DONE  val top-1 {r['final_val_top1']:.2f}% (best {r['best_val_top1']:.2f}%)")
    elif os.path.exists(log):
        rows = [json.loads(l) for l in open(log)]
        if rows:
            r = rows[-1]; print(f"finetune {init:<6}: epoch {r['epoch']+1}/50  val top-1 {r['val_top1']:.2f}%  {r['seconds']}s/ep")
mae = f"{W}/mae_vits_t4/train_log.jsonl"
if os.path.exists(mae):
    rows = [json.loads(l) for l in open(mae)]
    if rows:
        r = rows[-1]; print(f"MAE pretrain   : epoch {r['epoch']+1}/300  loss {r['loss']:.4f}  {r['seconds']}s/ep")
if os.path.exists(f"{W}/mae_vits_t4/probe_results.json"):
    print("MAE probe      :", json.load(open(f"{W}/mae_vits_t4/probe_results.json"))["mae_encoder"])
procs = subprocess.run("ps aux | grep -E 'finetune.py|pretrain_mae.py|eval_probe.py' | grep -v grep | wc -l",
                       shell=True, capture_output=True, text=True).stdout.strip()
tail = open(f"{W}/phase2.out", errors="ignore").read().replace("\r", "\n").strip().splitlines()[-3:] if os.path.exists(f"{W}/phase2.out") else []
print("python procs   :", procs)
print("DONE" if any("PHASE2_DONE" in l for l in tail) else ("RUNNING" if procs != "0" else "STOPPED"))
print("\n".join(tail).encode("ascii", "replace").decode())
