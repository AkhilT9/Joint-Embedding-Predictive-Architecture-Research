"""Join the uploaded checkpoint chunks, download imagenette2-320 if missing, start colab/run_ft.sh in the background.
Log: /content/work_dir/ft.out      Usage: colab exec -s jepa-ft -f colab\\colab_ft_launch.py"""
import glob, hashlib, os, subprocess, tarfile, urllib.request

ck = "/content/work_dir/ijepa_vits_224/checkpoint_59"
dst = f"{ck}/model.safetensors"
if not os.path.exists(dst):
    parts = sorted(glob.glob(f"{ck}/part_*"))
    with open(dst, "wb") as f:
        for p in parts:
            f.write(open(p, "rb").read())
    for p in parts:
        os.remove(p)
print("checkpoint md5", hashlib.md5(open(dst, "rb").read()).hexdigest(), os.path.getsize(dst))

root = "/content/data/imagenette2-320"
if not os.path.isdir(root):
    os.makedirs("/content/data", exist_ok=True)
    urllib.request.urlretrieve("https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz", "/content/data/i320.tgz")
    with tarfile.open("/content/data/i320.tgz") as t:
        t.extractall("/content/data", filter="data")
    os.remove("/content/data/i320.tgz")
print("data ready:", sorted(os.listdir(root)))

out = open("/content/work_dir/ft.out", "a")
p = subprocess.Popen(["bash", "/content/jepa/colab/run_ft.sh"], stdout=out, stderr=subprocess.STDOUT,
                     start_new_session=True)
print("launched pid", p.pid)
