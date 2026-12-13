

"""
Frozen-feature evaluation of a pretrained I-JEPA checkpoint.

Features = mean-pooled patch tokens of the (EMA) target encoder, no fine-tuning.
Two probes:
  - kNN (k=20, cosine, temperature-weighted vote): is the latent space organised by class?
  - Linear probe (logistic regression on frozen features): is class info linearly readable?

Every number is also computed for a randomly initialised encoder of the same
architecture, so you can see how much pretraining actually helped.

Usage:
    python eval_probe.py --experiment_dir work_dir/ijepa_t4 --path_to_data data/imagenette2-160
"""
import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from model import IJEPA
from pretrain import find_latest_checkpoint


def build_model(cfg):
    return IJEPA(
        img_size=cfg["img_size"], patch_size=cfg["patch_size"],
        encoder_embed_dim=cfg["encoder_embed_dim"], encoder_depth=cfg["encoder_depth"],
        encoder_num_heads=cfg["encoder_num_heads"],
        predictor_embed_dim=cfg["predictor_embed_dim"], predictor_depth=cfg["predictor_depth"],
        predictor_num_heads=cfg["predictor_num_heads"],
    )


@torch.no_grad()
def extract(encoder, loader, device):
    feats, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            tokens = encoder(x)                      # (B, N, D)
        feats.append(tokens.float().mean(dim=1).cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def knn_accuracy(train_f, train_y, test_f, test_y, k=20, T=0.07, num_classes=None):
    train_f = F.normalize(train_f, dim=1)
    test_f = F.normalize(test_f, dim=1)
    num_classes = num_classes or int(train_y.max()) + 1
    top1 = top5 = 0
    for i in range(0, len(test_f), 512):
        sim = test_f[i:i + 512] @ train_f.T                  # cosine similarity
        w, idx = sim.topk(k, dim=1)
        w = (w / T).exp()
        votes = torch.zeros(len(idx), num_classes)
        votes.scatter_add_(1, train_y[idx], w)
        pred = votes.topk(min(5, num_classes), dim=1).indices
        y = test_y[i:i + 512, None]
        top1 += (pred[:, :1] == y).any(1).sum().item()
        top5 += (pred == y).any(1).sum().item()
    return 100 * top1 / len(test_f), 100 * top5 / len(test_f)


def linear_probe(train_f, train_y, test_f, test_y):
    scaler = StandardScaler().fit(train_f.numpy())
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(scaler.transform(train_f.numpy()), train_y.numpy())
    return 100 * clf.score(scaler.transform(test_f.numpy()), test_y.numpy())


def evaluate(encoder, train_loader, val_loader, device, name):
    encoder.eval().to(device)
    tr_f, tr_y = extract(encoder, train_loader, device)
    va_f, va_y = extract(encoder, val_loader, device)
    k1, k5 = knn_accuracy(tr_f, tr_y, va_f, va_y)
    lin = linear_probe(tr_f, tr_y, va_f, va_y)
    feat_std = tr_f.std(0).mean().item()
    print(f"{name:<22} kNN top-1 {k1:6.2f}%  top-5 {k5:6.2f}%  | linear top-1 {lin:6.2f}%  "
          f"| feature std {feat_std:.4f}")
    return {"knn_top1": k1, "knn_top5": k5, "linear_top1": lin, "feature_std": feat_std}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment_dir", required=True)
    p.add_argument("--path_to_data", required=True)
    p.add_argument("--checkpoint", default="auto", help="folder name or 'auto' for latest")
    p.add_argument("--batch_size", default=256, type=int)
    p.add_argument("--num_workers", default=2, type=int)
    p.add_argument("--skip_random", action="store_true", help="skip random-init baseline")
    p.add_argument("--model_type", default="ijepa", choices=["ijepa", "mae"])
    args = p.parse_args()

    with open(os.path.join(args.experiment_dir, "config.json")) as f:
        cfg = json.load(f)

    ckpt = args.checkpoint
    if ckpt == "auto":
        ckpt = find_latest_checkpoint(args.experiment_dir)
    path_to_weights = os.path.join(args.experiment_dir, ckpt, "model.safetensors")
    print(f"Loading {path_to_weights}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tf = transforms.Compose([
        transforms.Resize(cfg["img_size"]),
        transforms.CenterCrop(cfg["img_size"]),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    val_split = "val" if os.path.isdir(os.path.join(args.path_to_data, "val")) else "validation"
    train_set = datasets.ImageFolder(os.path.join(args.path_to_data, "train"), tf)
    val_set = datasets.ImageFolder(os.path.join(args.path_to_data, val_split), tf)
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_set, shuffle=False, **kw)
    val_loader = DataLoader(val_set, shuffle=False, **kw)
    print(f"bank: {len(train_set)} train images | eval: {len(val_set)} {val_split} images "
          f"| {len(train_set.classes)} classes")

    results = {"checkpoint": ckpt}
    if args.model_type == "mae":
        from finetune import load_encoder
        results["mae_encoder"] = evaluate(load_encoder("mae", args.experiment_dir, cfg), train_loader, val_loader,
                                          device, "MAE encoder")
        out = os.path.join(args.experiment_dir, "probe_results.json")
        json.dump(results, open(out, "w"), indent=2)
        print(f"saved {out}")
        return
    model = build_model(cfg)
    model.load_state_dict(load_file(path_to_weights), strict=True)
    results["ijepa_target_encoder"] = evaluate(model.target_encoder, train_loader, val_loader, device,
                                               "I-JEPA target encoder")
    results["ijepa_context_encoder"] = evaluate(model.context_encoder, train_loader, val_loader, device,
                                                "I-JEPA context encoder")
    if not args.skip_random:
        torch.manual_seed(0)
        results["random_init"] = evaluate(build_model(cfg).target_encoder, train_loader, val_loader, device,
                                          "Random init")

    out = os.path.join(args.experiment_dir, "probe_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
