"""Launch the probe when the 224px run is finished. Prints WAITING / EVAL_LAUNCHED / EVAL_RUNNING / EVAL_DONE / TRAINING_DIED."""
import json, os, subprocess
EXP = "/content/work_dir/ijepa_vits_224"
total = json.load(open(f"{EXP}/config.json"))["epochs"]
done = sum(1 for _ in open(f"{EXP}/train_log.jsonl")) if os.path.exists(f"{EXP}/train_log.jsonl") else 0
procs = int(subprocess.run("ps aux | grep -E 'pretrain.py|eval_probe.py' | grep -v grep | wc -l",
                           shell=True, capture_output=True, text=True).stdout.strip())
if os.path.exists(f"{EXP}/probe_results.json"):
    print("EVAL_DONE")
elif os.path.exists("/content/work_dir/final224.out"):
    print("EVAL_RUNNING")
elif procs == 0 and done >= total:
    out = open("/content/work_dir/final224.out", "w")
    subprocess.Popen(["python", "eval_probe.py", "--experiment_dir", EXP, "--skip_random",
                      "--path_to_data", "/content/data/imagenette2-320", "--num_workers", "2"],
                     cwd="/content/jepa", stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    print("EVAL_LAUNCHED")
elif procs == 0:
    print(f"TRAINING_DIED at {done}/{total}")
else:
    print(f"WAITING {done}/{total}")
