import os, subprocess, tarfile, urllib.request
os.makedirs("/content/data", exist_ok=True)
url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
dst = "/content/data/imagenette2-160.tgz"
if not os.path.isdir("/content/data/imagenette2-160"):
    urllib.request.urlretrieve(url, dst)
    with tarfile.open(dst) as t:
        t.extractall("/content/data", filter="data")
    os.remove(dst)
root = "/content/data/imagenette2-160"
for split in ("train", "val"):
    n = sum(len(fs) for _, _, fs in os.walk(os.path.join(root, split)))
    print(split, len(os.listdir(os.path.join(root, split))), "classes,", n, "images")
