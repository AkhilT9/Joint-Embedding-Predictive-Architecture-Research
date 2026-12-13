import os, glob, subprocess
for log in sorted(glob.glob("/content/work_dir/*/train_log.jsonl")):
    lines = open(log).read().splitlines()
    print(f"== {log}  ({len(lines)} epochs logged)")
    for l in lines[-4:]:
        print("  ", l)
for out in sorted(glob.glob("/content/work_dir/*.out")):
    txt = open(out, errors="ignore").read().replace("\r", "\n").splitlines()
    txt = [l for l in txt if l.strip()]
    print(f"== {out} (last lines)")
    for l in txt[-6:]:
        print("  ", l[-200:])
ps = subprocess.run("ps aux | grep -E 'pretrain.py|eval_probe.py' | grep -v grep | wc -l",
                    shell=True, capture_output=True, text=True).stdout.strip()
print("running training/eval processes:", ps)
print(subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv"],
                     capture_output=True, text=True).stdout)
