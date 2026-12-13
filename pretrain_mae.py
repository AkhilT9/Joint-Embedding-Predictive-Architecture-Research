"""
MAE baseline that is directly comparable to our I-JEPA run.

Identical to pretrain.py in everything except the learning objective:
  - same encoder class (model.ContextEncoder, ViT-S/16 @160px), same init
  - same data + augmentation (jepa_train_transforms), batch size, epochs,
    AdamW betas, warmup + cosine LR schedule, grad clipping, fp16
MAE-specific parts (from He et al. 2021):
  - mask 75% of patches uniformly at random, encoder sees only the visible 25%
  - light transformer decoder (192-d, 4 blocks) with mask tokens
  - loss = MSE on per-patch-normalised PIXELS of the masked patches only
  - fixed weight decay 0.05

Saves <work_dir>/<name>/checkpoint_<epoch>/model.safetensors with keys prefixed
"encoder." so eval_probe.py --model_type mae and finetune.py can load it.

Usage:
    python pretrain_mae.py --path_to_data data/imagenette2-160 --working_directory work_dir \
        --experiment_name mae_vits_t4 --epochs 300
"""
import os
import json
import time
import math
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
from safetensors.torch import save_file
from tqdm import tqdm

from model import ContextEncoder, EncoderBlock, sincos_2d
from pretrain import jepa_train_transforms, get_lr, param_groups_weight_decay


class MAE(nn.Module):
    def __init__(self, img_size=160, patch_size=16, embed_dim=384, depth=12, num_heads=6,
                 dec_dim=192, dec_depth=4, dec_heads=6, mask_ratio=0.75):
        super().__init__()
        self.patch_size, self.mask_ratio = patch_size, mask_ratio
        self.encoder = ContextEncoder(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim,
                                      depth=depth, num_heads=num_heads)
        n, grid = self.encoder.patch_embed.num_patches, img_size // patch_size
        self.num_patches = n
        self.dec_embed = nn.Linear(embed_dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.dec_pos = nn.Parameter(sincos_2d(dec_dim, grid), requires_grad=False)
        self.dec_blocks = nn.ModuleList([EncoderBlock(True, dec_dim, dec_heads, 4, 0., 0., 0., nn.GELU, nn.LayerNorm)
                                         for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(dec_dim, eps=1e-6)
        self.dec_pred = nn.Linear(dec_dim, patch_size ** 2 * 3)
        nn.init.normal_(self.mask_token, std=0.02)
        for m in [self.dec_embed, self.dec_pred, *self.dec_blocks.modules()]:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def patchify(self, x):                                   # (B,3,H,W) -> (B,N,p*p*3)
        p = self.patch_size
        B, C, H, W = x.shape
        x = x.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 3, 5, 1)
        return x.reshape(B, (H // p) * (W // p), p * p * C)

    def forward(self, x):
        B, N = x.shape[0], self.num_patches
        n_keep = int(N * (1 - self.mask_ratio))
        shuffle = torch.rand(B, N, device=x.device).argsort(dim=1)
        restore = shuffle.argsort(dim=1)
        keep = shuffle[:, :n_keep]

        z = self.dec_embed(self.encoder(x, keep))                # encoder sees 25% only
        mask_tokens = self.mask_token.expand(B, N - n_keep, -1)
        z = torch.cat([z, mask_tokens], dim=1)
        z = torch.gather(z, 1, restore.unsqueeze(-1).expand(-1, -1, z.shape[-1]))  # back to grid order
        z = z + self.dec_pos
        for blk in self.dec_blocks:
            z = blk(z)
        pred = self.dec_pred(self.dec_norm(z))                   # (B,N,768) pixels

        target = self.patchify(x)
        mean, var = target.mean(-1, keepdim=True), target.var(-1, keepdim=True)
        target = (target - mean) / (var + 1e-6) ** 0.5           # norm_pix_loss
        mask = torch.ones(B, N, device=x.device)
        mask[:, :n_keep] = 0
        mask = torch.gather(mask, 1, restore)                    # 1 = masked
        loss = ((pred.float() - target.float()) ** 2).mean(-1)
        return (loss * mask).sum() / mask.sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path_to_data", required=True)
    p.add_argument("--working_directory", default="work_dir")
    p.add_argument("--experiment_name", default="mae_vits_t4")
    p.add_argument("--epochs", default=300, type=int)
    p.add_argument("--warmup_epochs", default=15, type=int)
    p.add_argument("--batch_size", default=256, type=int)
    p.add_argument("--start_lr", default=1e-4, type=float)
    p.add_argument("--learning_rate", default=5e-4, type=float)
    p.add_argument("--final_lr", default=1e-6, type=float)
    p.add_argument("--weight_decay", default=0.05, type=float)
    p.add_argument("--max_grad_norm", default=1.0, type=float)
    p.add_argument("--img_size", default=160, type=int)
    p.add_argument("--patch_size", default=16, type=int)
    p.add_argument("--encoder_embed_dim", default=384, type=int)
    p.add_argument("--encoder_depth", default=12, type=int)
    p.add_argument("--encoder_num_heads", default=6, type=int)
    p.add_argument("--mask_ratio", default=0.75, type=float)
    p.add_argument("--save_interval", default=25, type=int)
    p.add_argument("--num_workers", default=2, type=int)
    args = p.parse_args()

    exp = os.path.join(args.working_directory, args.experiment_name)
    os.makedirs(exp, exist_ok=True)
    with open(os.path.join(exp, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    model = MAE(args.img_size, args.patch_size, args.encoder_embed_dim, args.encoder_depth,
                args.encoder_num_heads, mask_ratio=args.mask_ratio).to(device)
    trainset = datasets.ImageFolder(os.path.join(args.path_to_data, "train"), jepa_train_transforms(args.img_size))
    loader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.num_workers > 0)
    groups = param_groups_weight_decay([model])
    for g in groups:
        g["weight_decay"] = args.weight_decay if g["apply_wd"] else 0.0
    opt = torch.optim.AdamW(groups, lr=args.start_lr, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    # resume
    start_epoch, state_path = 0, os.path.join(exp, "train_state.pt")
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location=device)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        start_epoch = st["epoch"] + 1
        print(f"resumed from epoch {st['epoch']}")

    steps_per_epoch = len(loader)
    total, warm = steps_per_epoch * args.epochs, steps_per_epoch * args.warmup_epochs
    log = open(os.path.join(exp, "train_log.jsonl"), "a")
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for i, (x, _) in enumerate(tqdm(loader, desc=f"epoch {epoch}", mininterval=10)):
            step = epoch * steps_per_epoch + i
            lr = get_lr(step, warm, total, args.start_lr, args.learning_rate, args.final_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            x = x.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = model(x)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(opt); scaler.update()
            tot += loss.item()
        row = {"epoch": epoch, "loss": tot / steps_per_epoch, "lr": lr, "seconds": round(time.time() - t0, 1)}
        print(row, flush=True)
        log.write(json.dumps(row) + "\n"); log.flush()

        if (epoch + 1) % args.save_interval == 0 or epoch + 1 == args.epochs:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": epoch}, state_path)
        if epoch + 1 == args.epochs:
            ck = os.path.join(exp, f"checkpoint_{epoch}")
            os.makedirs(ck, exist_ok=True)
            save_file({f"encoder.{k}": v.contiguous() for k, v in model.encoder.state_dict().items()},
                      os.path.join(ck, "model.safetensors"))
            print("saved", ck)


if __name__ == "__main__":
    main()
