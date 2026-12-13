"""
Supervised fine-tuning on Imagenette (labels used now), starting from:
  --init ijepa   : I-JEPA target encoder  (work_dir/ijepa_vits_t4)
  --init mae     : MAE encoder            (work_dir/mae_vits_t4)
  --init random  : no pretraining (train ViT-S from scratch)
Model = encoder -> mean-pool -> linear head. Whole network is trained.
Same recipe for every init; pretrained encoders use layer-wise LR decay (0.75),
standard for MAE / I-JEPA fine-tuning; scratch uses no decay (it would only hurt).

Usage:
    python finetune.py --init ijepa --experiment_dir work_dir/ijepa_vits_t4 --path_to_data data/imagenette2-160
"""
import os
import json
import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from safetensors.torch import load_file
from tqdm import tqdm

from model import ContextEncoder
from pretrain import get_lr, find_latest_checkpoint

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Classifier(nn.Module):
    def __init__(self, encoder, dim, num_classes):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.01); nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.encoder(x).mean(dim=1))


def load_encoder(init, exp_dir, cfg):
    enc = ContextEncoder(img_size=cfg["img_size"], patch_size=cfg["patch_size"], embed_dim=cfg["encoder_embed_dim"],
                         depth=cfg["encoder_depth"], num_heads=cfg["encoder_num_heads"])
    if init == "random":
        return enc
    sd = load_file(os.path.join(exp_dir, find_latest_checkpoint(exp_dir), "model.safetensors"))
    prefix = "target_encoder." if init == "ijepa" else "encoder."
    enc.load_state_dict({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}, strict=True)
    return enc


def param_groups(model, depth, base_lr, wd, layer_decay):
    """layer-wise LR decay: head gets base_lr, block i gets base_lr * decay^(depth - i)."""
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("encoder.patch_embed"):
            layer = 0
        elif n.startswith("encoder.blocks."):
            layer = int(n.split(".")[2]) + 1
        else:
            layer = depth + 1                                   # final norm + head
        no_wd = p.ndim <= 1 or n.endswith(".bias")
        key = (layer, no_wd)
        if key not in groups:
            groups[key] = {"params": [], "weight_decay": 0.0 if no_wd else wd,
                           "lr_scale": layer_decay ** (depth + 1 - layer)}
        groups[key]["params"].append(p)
    return list(groups.values())


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            correct += (model(x).argmax(1) == y).sum().item()
        n += len(y)
    return 100 * correct / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", choices=["ijepa", "mae", "random"], required=True)
    p.add_argument("--experiment_dir", required=True, help="pretraining dir (config.json is read from here)")
    p.add_argument("--path_to_data", required=True)
    p.add_argument("--out_dir", default="work_dir/finetune")
    p.add_argument("--epochs", default=50, type=int)
    p.add_argument("--warmup_epochs", default=5, type=int)
    p.add_argument("--batch_size", default=128, type=int)
    p.add_argument("--lr", default=1e-3, type=float)
    p.add_argument("--weight_decay", default=0.05, type=float)
    p.add_argument("--layer_decay", default=0.75, type=float)
    p.add_argument("--label_smoothing", default=0.1, type=float)
    p.add_argument("--num_workers", default=2, type=int)
    args = p.parse_args()

    cfg = json.load(open(os.path.join(args.experiment_dir, "config.json")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    size = cfg["img_size"]
    train_tf = transforms.Compose([transforms.RandomResizedCrop(size, scale=(0.35, 1.0)),
                                   transforms.RandomHorizontalFlip(),
                                   transforms.RandAugment(num_ops=2, magnitude=9),
                                   transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    val_tf = transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size),
                                 transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    split = "val" if os.path.isdir(os.path.join(args.path_to_data, "val")) else "validation"
    train = datasets.ImageFolder(os.path.join(args.path_to_data, "train"), train_tf)
    val = datasets.ImageFolder(os.path.join(args.path_to_data, split), val_tf)
    kw = dict(num_workers=args.num_workers, pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, drop_last=True, **kw)
    val_loader = DataLoader(val, batch_size=256, **kw)

    model = Classifier(load_encoder(args.init, args.experiment_dir, cfg), cfg["encoder_embed_dim"],
                       len(train.classes)).to(device)
    layer_decay = 1.0 if args.init == "random" else args.layer_decay
    opt = torch.optim.AdamW(param_groups(model, cfg["encoder_depth"], args.lr, args.weight_decay, layer_decay),
                            lr=args.lr, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    out = os.path.join(args.out_dir, args.init)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.jsonl"), "w")
    steps = len(train_loader)
    total, warm = steps * args.epochs, steps * args.warmup_epochs
    best = 0.0
    for epoch in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for i, (x, y) in enumerate(tqdm(train_loader, desc=f"{args.init} ep {epoch}", mininterval=10)):
            lr = get_lr(epoch * steps + i, warm, total, 0.0, args.lr, 1e-6)
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_scale"]
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tot += loss.item()
        acc = evaluate(model, val_loader, device)
        best = max(best, acc)
        row = {"epoch": epoch, "train_loss": tot / steps, "val_top1": acc, "seconds": round(time.time() - t0, 1)}
        print(row, flush=True)
        log.write(json.dumps(row) + "\n"); log.flush()
    res = {"init": args.init, "final_val_top1": acc, "best_val_top1": best, "epochs": args.epochs}
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, os.path.join(out, "model.safetensors"))
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=2)
    print("RESULT", res)


if __name__ == "__main__":
    main()
