"""Continue I-JEPA at 224x224 from the 160px checkpoint (60 epochs), in the background.
Also downloads imagenette2-320 if missing.  Log: /content/work_dir/ijepa_vits_224.out
Usage: colab exec -s jepa-t4 -f colab\\colab_launch224.py   (add EPOCHS=1 env for a timing test)"""
import os, subprocess, sys, tarfile, urllib.request

root = "/content/data/imagenette2-320"
if not os.path.isdir(root):
    os.makedirs("/content/data", exist_ok=True)
    urllib.request.urlretrieve("https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz", "/content/data/i320.tgz")
    with tarfile.open("/content/data/i320.tgz") as t:
        t.extractall("/content/data", filter="data")
    os.remove("/content/data/i320.tgz")
print("data ready:", sorted(os.listdir(root)))

epochs = os.environ.get("EPOCHS", "60")
name = "ijepa_vits_224" if epochs == "60" else f"ijepa_vits_224_test{epochs}"
cmd = [
    "accelerate", "launch", "--num_processes", "1", "--num_machines", "1",
    "--mixed_precision", "fp16", "--dynamo_backend", "no",
    "pretrain.py",
    "--experiment_name", name, "--wandb_run_name", name,
    "--path_to_data", root, "--working_directory", "/content/work_dir",
    "--init_from", "/content/work_dir/ijepa_vits_t4/checkpoint_299/model.safetensors",
    "--epochs", epochs, "--warmup_epochs", "5" if epochs == "60" else "1", "--save_checkpoint_interval", "10",
    "--per_gpu_batch_size", "256", "--num_workers", "2",
    "--img_size", "224", "--patch_size", "16",
    "--encoder_embed_dim", "384", "--encoder_depth", "12", "--encoder_num_heads", "6",
    "--predictor_embed_dim", "192", "--predictor_depth", "6", "--predictor_num_heads", "6",
    # continued training: gentler LR peak, WD already at its final value, EMA starts slower-moving
    "--start_lr", "5e-5", "--learning_rate", "2.5e-4", "--final_lr", "1e-6",
    "--start_weight_decay", "0.4", "--final_weight_decay", "0.4",
    "--ema_momentum_start", "0.998", "--ema_momentum_end", "1.0",
    "--resume_from_checkpoint", "auto",
]
out = open(f"/content/work_dir/{name}.out", "a")
p = subprocess.Popen(cmd, cwd="/content/jepa", stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
print("launched", name, "pid", p.pid)
