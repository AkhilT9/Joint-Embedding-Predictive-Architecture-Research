"""
Visualise a finished I-JEPA run (CPU is fine):
  1. training curves from train_log.jsonl  -> <exp>/training_curves.png
  2. t-SNE of frozen val-set features, trained vs random init -> <exp>/tsne_trained_vs_random.png

Usage:
    python visualize_results.py --experiment_dir work_dir/ijepa_vits_t4 --path_to_data data/imagenette2-160
"""
import os
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from safetensors.torch import load_file
from sklearn.manifold import TSNE

from eval_probe import build_model, extract
from pretrain import find_latest_checkpoint

NAMES = {"n01440764": "tench", "n02102040": "springer", "n02979186": "cassette player",
         "n03000684": "chain saw", "n03028079": "church", "n03394916": "French horn",
         "n03417042": "garbage truck", "n03425413": "gas pump", "n03445777": "golf ball",
         "n03888257": "parachute"}


def plot_curves(exp):
    rows = [json.loads(l) for l in open(os.path.join(exp, "train_log.jsonl"))]
    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    panels = [("loss", "Prediction loss (Smooth-L1 in latent space)", "tab:blue"),
              ("target_std", "Target feature std (collapse if -> 0)", "tab:green"),
              ("lr", "Learning rate (warmup + cosine)", "tab:orange"),
              ("ema", "EMA momentum of target encoder", "tab:purple")]
    for a, (k, title, c) in zip(ax.flat, panels):
        a.plot(ep, [r[k] for r in rows], color=c, lw=1.6)
        a.set_title(title, fontsize=11)
        a.set_xlabel("epoch")
        a.grid(alpha=.3)
    ax[0, 0].set_yscale("log")
    fig.suptitle("I-JEPA ViT-S/16 on Imagenette - 300 epochs on a T4", fontsize=13)
    fig.tight_layout()
    out = os.path.join(exp, "training_curves.png")
    fig.savefig(out, dpi=150)
    print("saved", out)


def plot_tsne(exp, data, cfg, n_per_class):
    tf = transforms.Compose([
        transforms.Resize(cfg["img_size"]), transforms.CenterCrop(cfg["img_size"]), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    split = "val" if os.path.isdir(os.path.join(data, "val")) else "validation"
    ds = datasets.ImageFolder(os.path.join(data, split), tf)
    rng = np.random.default_rng(0)
    targets = np.array(ds.targets)
    idx = np.concatenate([rng.choice(np.where(targets == c)[0], min(n_per_class, (targets == c).sum()), replace=False)
                          for c in range(len(ds.classes))])
    loader = DataLoader(torch.utils.data.Subset(ds, idx), batch_size=64, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trained = build_model(cfg)
    ckpt = find_latest_checkpoint(exp)
    trained.load_state_dict(load_file(os.path.join(exp, ckpt, "model.safetensors")), strict=True)
    torch.manual_seed(0)
    random = build_model(cfg)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    cmap = plt.get_cmap("tab10")
    for a, (title, enc) in zip(axes, [("Random init (no training)", random.target_encoder),
                                      (f"I-JEPA trained ({ckpt}, no labels used)", trained.target_encoder)]):
        print("extracting:", title)
        f, y = extract(enc.eval().to(device), loader, device)
        emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(f.numpy())
        y = y.numpy()
        for c in range(len(ds.classes)):
            m = y == c
            a.scatter(emb[m, 0], emb[m, 1], s=7, color=cmap(c), alpha=.75,
                      label=NAMES.get(ds.classes[c], ds.classes[c]))
        a.set_title(title, fontsize=12)
        a.set_xticks([]); a.set_yticks([])
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, .5), markerscale=3, frameon=False)
    fig.suptitle("t-SNE of frozen features on Imagenette val (colour = true class, never seen in training)",
                 fontsize=13)
    fig.tight_layout()
    out = os.path.join(exp, "tsne_trained_vs_random.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--experiment_dir", required=True)
    p.add_argument("--path_to_data", required=True)
    p.add_argument("--n_per_class", default=150, type=int)
    args = p.parse_args()
    cfg = json.load(open(os.path.join(args.experiment_dir, "config.json")))
    plot_curves(args.experiment_dir)
    plot_tsne(args.experiment_dir, args.path_to_data, cfg, args.n_per_class)
