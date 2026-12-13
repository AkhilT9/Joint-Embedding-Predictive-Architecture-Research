"""
Live demo: image search with the trained (360-epoch) I-JEPA encoder. No labels are used to search.

Give it any photo -> it finds the 5 most similar images among 1,500 training images (150 per class),
comparing the trained model against the same network with random (untrained) weights.

    .venv\\Scripts\\python.exe demo_search.py                      # random validation photo
    .venv\\Scripts\\python.exe demo_search.py --image my_dog.jpg   # your own photo

First run builds a feature "index" of the dataset (a few minutes on CPU) and caches it;
after that every search takes a few seconds.
"""
import os
import json
import random
import argparse
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from safetensors.torch import load_file

from eval_probe import build_model, extract
from pretrain import find_latest_checkpoint

NAMES = {"n01440764": "tench (fish)", "n02102040": "springer (dog)", "n03000684": "chain saw",
         "n02979186": "cassette player", "n03028079": "church", "n03394916": "French horn",
         "n03417042": "garbage truck", "n03425413": "gas pump", "n03445777": "golf ball",
         "n03888257": "parachute"}


def get_encoders(exp):
    cfg = json.load(open(os.path.join(exp, "config.json")))
    trained = build_model(cfg)
    ckpt = find_latest_checkpoint(exp)
    trained.load_state_dict(load_file(os.path.join(exp, ckpt, "model.safetensors")), strict=True)
    torch.manual_seed(0)
    random_init = build_model(cfg)
    return cfg, ckpt, {"trained": trained.target_encoder.eval(), "untrained": random_init.target_encoder.eval()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=None, help="path to any photo (default: random validation image)")
    p.add_argument("--experiment_dir", default="work_dir/ijepa_vits_224")
    p.add_argument("--path_to_data", default="data/imagenette2-160")
    p.add_argument("--k", default=5, type=int)
    p.add_argument("--per_class", default=150, type=int, help="gallery images per class to index")
    args = p.parse_args()

    cfg, ckpt, encoders = get_encoders(args.experiment_dir)
    size = cfg["img_size"]
    tf = transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size), transforms.ToTensor(),
                             transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    gallery = datasets.ImageFolder(os.path.join(args.path_to_data, "train"), tf)
    # balanced subset: first N images of each class (keeps the one-time index build short on CPU)
    keep, seen = [], {}
    for i, (_, y) in enumerate(gallery.samples):
        if seen.get(y, 0) < args.per_class:
            keep.append(i); seen[y] = seen.get(y, 0) + 1
    gallery.samples = [gallery.samples[i] for i in keep]
    gallery.targets = [s[1] for s in gallery.samples]

    # feature index of the gallery (cached after the first run)
    cache = os.path.join(args.experiment_dir, f"search_index_{ckpt}_{args.per_class}pc.pt")
    if os.path.exists(cache):
        index = torch.load(cache)
    else:
        print(f"Building search index of {len(gallery)} images (one time, a few minutes on CPU)...")
        loader = DataLoader(gallery, batch_size=128, num_workers=2)
        index = {}
        for name, enc in encoders.items():
            print(f"  encoding with {name} model...")
            f, _ = extract(enc, loader, torch.device("cpu"))
            index[name] = F.normalize(f, dim=1)
        torch.save(index, cache)
        print("  saved", cache)

    # query image
    if args.image:
        path = args.image
        folder = os.path.basename(os.path.dirname(os.path.abspath(path)))
        true_cls = NAMES.get(folder)          # known only if the photo comes from the dataset
    else:
        split = "val" if os.path.isdir(os.path.join(args.path_to_data, "val")) else "validation"
        val = datasets.ImageFolder(os.path.join(args.path_to_data, split))
        path, y = random.choice(val.samples)
        true_cls = NAMES.get(val.classes[y], val.classes[y])
    query_img = Image.open(path).convert("RGB")
    x = tf(query_img).unsqueeze(0)

    fig, axes = plt.subplots(2, args.k + 1, figsize=(2.6 * (args.k + 1), 6))
    print(f"\nQuery: {path}" + (f"   (true class: {true_cls})" if true_cls else ""))
    for row, (name, enc) in enumerate([("trained", encoders["trained"]), ("untrained", encoders["untrained"])]):
        with torch.no_grad():
            q = F.normalize(enc(x).mean(dim=1), dim=1)
        sims, idx = (index[name] @ q.T).squeeze(1).topk(args.k)
        hits = [NAMES.get(gallery.classes[gallery.targets[i]], "?") for i in idx.tolist()]
        label = "I-JEPA (360 epochs)" if name == "trained" else "untrained model"
        print(f"  {label:<20}: " + ", ".join(hits))

        axes[row, 0].imshow(query_img.resize((size, size)))
        axes[row, 0].set_title("QUERY" + (f"\n{true_cls}" if true_cls else ""), fontsize=10, fontweight="bold")
        axes[row, 0].set_ylabel(label, fontsize=11, fontweight="bold")
        for j, (i, s, h) in enumerate(zip(idx.tolist(), sims.tolist(), hits), start=1):
            axes[row, j].imshow(Image.open(gallery.samples[i][0]).convert("RGB").resize((size, size)))
            ok = true_cls is None or h == true_cls
            axes[row, j].set_title(f"{h}\nsim {s:.2f}", fontsize=9, color="green" if ok else "red")
        for a in axes[row]:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Image search with frozen features - no labels used to search\n"
                 "top: trained I-JEPA   |   bottom: same network, untrained", fontsize=12)
    fig.tight_layout(h_pad=2.5)
    out ="work_dir/demo_search_result.png"
    fig.savefig(out, dpi=110)
    print(f"\nsaved {out}")
    plt.show()


if __name__ == "__main__":
    main()
