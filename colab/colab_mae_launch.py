"""Download imagenette2-160 if missing, then start colab/run_mae.sh in the background.
Log: /content/work_dir/mae.out      Usage: colab exec -s jepa-mae -f colab\\colab_mae_launch.py"""
import os, subprocess, tarfile, urllib.request

root = "/content/data/imagenette2-160"
if not os.path.isdir(root):
    os.makedirs("/content/data", exist_ok=True)
    urllib.request.urlretrieve("https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz", "/content/data/i160.tgz")
    with tarfile.open("/content/data/i160.tgz") as t:
        t.extractall("/content/data", filter="data")
    os.remove("/content/data/i160.tgz")
print("data ready:", sorted(os.listdir(root)))

os.makedirs("/content/work_dir", exist_ok=True)
out = open("/content/work_dir/mae.out", "a")
p = subprocess.Popen(["bash", "/content/jepa/colab/run_mae.sh"], stdout=out, stderr=subprocess.STDOUT,
                     start_new_session=True)
print("launched pid", p.pid)
