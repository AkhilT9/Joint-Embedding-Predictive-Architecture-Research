import os
import copy
import json
import math
import shutil
import time
import numpy as np
import torch
import torch.nn as nn
import argparse
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from accelerate import Accelerator
from safetensors.torch import load_file
import matplotlib.pyplot as plt
from PIL import ImageFilter

from model import IJEPA
from masking import IJEPAMaskSampler
 
import warnings
warnings.filterwarnings("ignore")

### SCHEDULERS ###
def linear_ema_momentum(step, total_steps, start=0.996, end=1.0):
    """linear ema schedule"""
    return start + (end - start) * step / total_steps

def get_lr(step, warmup_steps, total_steps, start_lr, peak_lr, final_lr):
    """linear increase for warmup steps + cos decay for remaining"""
    if step < warmup_steps:
        return start_lr + (peak_lr - start_lr) * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
    return final_lr + (peak_lr - final_lr) * cosine

def get_wd(step, total_steps, start_wd, final_wd):
    """linear wd schedule"""
    return start_wd + (final_wd - start_wd) * step / total_steps

### TRANSFORMS ###
class GaussianBlur(object):
    def __init__(self, p=0.5, radius_min=0.1, radius_max=2.):
        self.prob = p
        self.radius_min = radius_min
        self.radius_max = radius_max

    def __call__(self, img):
        if torch.bernoulli(torch.tensor(self.prob)) == 0:
            return img

        radius = self.radius_min + torch.rand(1) * (self.radius_max - self.radius_min)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))
    
def jepa_train_transforms(
    crop_size=224,
    crop_scale=(0.3, 1.0),
    color_jitter=1.0,
    horizontal_flip=False,
    color_distortion=False,
    gaussian_blur=False,
    normalization=((0.485, 0.456, 0.406),
                   (0.229, 0.224, 0.225))
):
    def get_color_distortion(s=1.0):
        # s is the strength of color distortion.
        color_jitter = transforms.ColorJitter(0.8*s, 0.8*s, 0.8*s, 0.2*s)
        rnd_color_jitter = transforms.RandomApply([color_jitter], p=0.8)
        rnd_gray = transforms.RandomGrayscale(p=0.2)
        color_distort = transforms.Compose([
            rnd_color_jitter,
            rnd_gray])
        return color_distort

    transform_list = []
    transform_list += [transforms.RandomResizedCrop(crop_size, scale=crop_scale)]
    if horizontal_flip:
        transform_list += [transforms.RandomHorizontalFlip()]
    if color_distortion:
        transform_list += [get_color_distortion(s=color_jitter)]
    if gaussian_blur:
        transform_list += [GaussianBlur(p=0.5)]
    transform_list += [transforms.ToTensor()]
    transform_list += [transforms.Normalize(normalization[0], normalization[1])]
    transform = transforms.Compose(transform_list)

    return transform

def parse_args():
    parser = argparse.ArgumentParser(description="I-JEPA Self-Supervised Pre-Training")
 
    parser.add_argument("--experiment_name", required=True, type=str)
    parser.add_argument("--wandb_run_name", required=True, type=str)
    parser.add_argument("--path_to_data", required=True, type=str,
                        help="Path to ImageNet root (contains /train subfolder)")
    parser.add_argument("--working_directory", required=True, type=str)
 
    parser.add_argument("--epochs", default=300, type=int)
    parser.add_argument("--warmup_epochs", default=15, type=int)
    parser.add_argument("--per_gpu_batch_size", default=512, type=int)
    parser.add_argument("--gradient_accumulation_steps", default=1, type=int)
    parser.add_argument("--start_lr", default=1e-4, type=float,
                        help="LR at start of linear warmup")
    parser.add_argument("--learning_rate", default=1e-3, type=float,
                        help="Peak LR reached at end of warmup")
    parser.add_argument("--final_lr", default=1e-6, type=float,
                        help="LR at end of cosine decay")
    parser.add_argument("--start_weight_decay", default=0.04, type=float,
                        help="Weight decay at start of training")
    parser.add_argument("--final_weight_decay", default=0.4, type=float,
                        help="Weight decay at end of training (linearly increased)")
    parser.add_argument("--max_grad_norm", default=1.0, type=float)
    parser.add_argument("--save_checkpoint_interval", default=10, type=int)
    parser.add_argument("--resume_from_checkpoint", default=None, type=str,
                        help="checkpoint folder name (e.g. checkpoint_49), or 'auto' for the latest one")
 
    parser.add_argument("--ema_momentum_start", default=0.996, type=float,
                        help="Starting EMA momentum (annealed up toward ema_momentum_end)")
    parser.add_argument("--ema_momentum_end", default=1.000, type=float)
    parser.add_argument("--init_from", default=None, type=str,
                        help="model.safetensors to initialise weights from (new schedule, any img_size)")
 
    parser.add_argument("--img_size", default=224, type=int)
    parser.add_argument("--patch_size", default=16, type=int)
    parser.add_argument("--encoder_embed_dim", default=768, type=int)
    parser.add_argument("--encoder_depth", default=12, type=int)
    parser.add_argument("--encoder_num_heads", default=12, type=int)
 
    parser.add_argument("--predictor_embed_dim", default=384, type=int)
    parser.add_argument("--predictor_depth", default=6, type=int)
    parser.add_argument("--predictor_num_heads", default=12, type=int)
 
    parser.add_argument("--num_target_blocks", default=4, type=int)
    parser.add_argument("--min_target_scale", default=0.15, type=float)
    parser.add_argument("--max_target_scale", default=0.2, type=float)
    parser.add_argument("--min_aspect_ratio", default=0.75, type=float)
    parser.add_argument("--max_aspect_ratio", default=1.5, type=float)
 
    parser.add_argument("--num_workers", default=16, type=int)
 
    parser.add_argument("--log_wandb",  action=argparse.BooleanOptionalAction, default=False)

 
    return parser.parse_args()

class JEPACollate:
    """
    Collate fn that also samples the masks. Written as a class (not a closure)
    so it can be pickled into DataLoader worker processes on every OS.
    """
    def __init__(self, mask_sampler):
        self.mask_sampler = mask_sampler

    def __call__(self, batch):
        images, _ = zip(*batch)  # labels unused

        images = torch.stack(images, dim=0)  # (B, C, H, W)
        B = images.shape[0]

        # Sample masks (still on CPU)
        context_ids, target_ids = self.mask_sampler.sample(B)

        # reshape
        context_ids = context_ids[:, 0, :]       # (B, Nc)
        target_ids  = target_ids.flatten(1)      # (B, npred * Nt)

        return {
            "images": images,
            "context_ids": context_ids,
            "target_ids": target_ids
        }

def param_groups_weight_decay(modules):
    """
    Split params into two groups: weights (decayed) and biases / norm params /
    tokens (not decayed), as in the original I-JEPA code.
    """
    decay, no_decay = [], []
    for module in modules:
        for name, p in module.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith(".bias") or "token" in name:
                no_decay.append(p)
            else:
                decay.append(p)
    return [
        {"params": decay, "apply_wd": True},
        {"params": no_decay, "apply_wd": False, "weight_decay": 0.0},
    ]

def find_latest_checkpoint(path_to_experiment):
    if not os.path.isdir(path_to_experiment):
        return None
    ckpts = [d for d in os.listdir(path_to_experiment) if d.startswith("checkpoint_")]
    ckpts = [d for d in ckpts if d.split("_")[-1].isdigit()]
    if not ckpts:
        return None
    return max(ckpts, key=lambda d: int(d.split("_")[-1]))

def main():

    args = parse_args()
    
    ### Init Accelerator ###
    path_to_experiment = os.path.join(args.working_directory, args.experiment_name)
    accelerator = Accelerator(
        project_dir=path_to_experiment,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with="wandb" if args.log_wandb else None,
    )
    
    ### Weights & Biases ###
    if args.log_wandb:
        accelerator.init_trackers(
            args.experiment_name,
            config=vars(args),
            init_kwargs={"wandb": {"name": args.wandb_run_name}},
        )
    
    ### Model ###
    model = IJEPA(
        img_size=args.img_size,
        patch_size=args.patch_size,
        encoder_embed_dim=args.encoder_embed_dim,
        encoder_depth=args.encoder_depth,
        encoder_num_heads=args.encoder_num_heads,
        predictor_embed_dim=args.predictor_embed_dim,
        predictor_depth=args.predictor_depth,
        predictor_num_heads=args.predictor_num_heads,
    )
    if args.init_from:
        # start from earlier weights (e.g. a 160px run). pos_embeds are fixed sin-cos and depend on
        # the image size, so they are skipped and recomputed for the new resolution.
        sd = {k: v for k, v in load_file(args.init_from).items() if "pos_embed" not in k}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert all("pos_embed" in k for k in missing) and not unexpected, (missing, unexpected)
        accelerator.print(f"Initialised from {args.init_from} ({len(sd)} tensors, pos_embeds recomputed)")

    ### Data ###
    train_transforms = jepa_train_transforms(args.img_size)
    path_to_train = os.path.join(args.path_to_data, "train")
    trainset = datasets.ImageFolder(path_to_train, transform=train_transforms)

    mask_sampler = IJEPAMaskSampler(
        img_size=args.img_size, 
        patch_size=args.patch_size, 
        pred_mask_scale=(args.min_target_scale, args.max_target_scale), 
        aspect_ratio=(args.min_aspect_ratio, args.max_aspect_ratio), 
        npred=args.num_target_blocks
    )
    
    collate_fn = JEPACollate(mask_sampler)

    mini_batchsize = args.per_gpu_batch_size // args.gradient_accumulation_steps
    trainloader = DataLoader(
        trainset,
        batch_size=mini_batchsize,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=collate_fn
    )

    ### Optimizer  (only context_encoder + predictor, NOT target_encoder) ###
    trainable_params = (
        list(model.context_encoder.parameters())
        + list(model.predictor.parameters())
    )
    optimizer = torch.optim.AdamW(
        param_groups_weight_decay([model.context_encoder, model.predictor]),
        lr=args.start_lr, # will be overridden each step manually
        weight_decay=args.start_weight_decay,
        betas=(0.9, 0.95),
    )

    ### Save the run config so evaluation can rebuild the same model ###
    if accelerator.is_main_process:
        os.makedirs(path_to_experiment, exist_ok=True)
        with open(os.path.join(path_to_experiment, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
    path_to_log = os.path.join(path_to_experiment, "train_log.jsonl")
 
    
    ### Schedule constants (computed in steps, not epochs) ###
    num_training_steps = len(trainloader) * args.epochs // args.gradient_accumulation_steps
    num_warmup_steps  = len(trainloader) * args.warmup_epochs // args.gradient_accumulation_steps

    ### Prepare with Accelerate ###
    model, optimizer, trainloader = accelerator.prepare(
        model, optimizer, trainloader
    )
    
    ### Resume ###
    starting_epoch = 0
    resume = args.resume_from_checkpoint
    if resume == "auto":
        resume = find_latest_checkpoint(path_to_experiment)
        if resume is None:
            accelerator.print("No checkpoint found, starting from scratch")
    if resume is not None:
        accelerator.print(f"Resuming from checkpoint: {resume}")
        path_to_ckpt = os.path.join(path_to_experiment, resume)
        accelerator.load_state(path_to_ckpt)
        # checkpoint_N is saved at the END of epoch N, so continue with N+1
        starting_epoch = int(resume.split("_")[-1]) + 1
    
    ### Global step counter for EMA schedule ###
    global_step = starting_epoch * (len(trainloader) // args.gradient_accumulation_steps)
    
    for epoch in range(starting_epoch, args.epochs):
    
        accelerator.print(f"\n --- Epoch {epoch} --- ")
        model.train()
    
        train_losses  = []
        target_stds = []
        epoch_start = time.time()
        accumulated_loss = 0.0
        progress_bar = tqdm(
            range(len(trainloader) // args.gradient_accumulation_steps),
            disable=not accelerator.is_local_main_process,
        )
    
        for batch in trainloader:   # labels not needed for JEPA
            images = batch["images"].to(accelerator.device)
            context_ids = batch["context_ids"].to(accelerator.device)
            target_ids = batch["target_ids"].to(accelerator.device)
            
            B = images.shape[0]

            with accelerator.accumulate(model):
    
                loss = model(images, context_ids, target_ids)
                accumulated_loss += loss.detach() / args.gradient_accumulation_steps
    
                accelerator.backward(loss)
    
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)

                current_lr = get_lr(global_step, num_warmup_steps, num_training_steps,
                                 args.start_lr, args.learning_rate, args.final_lr)
                current_wd = get_wd(global_step, num_training_steps,
                                    args.start_weight_decay, args.final_weight_decay)
                
                for param_group in optimizer.param_groups:
                    param_group["lr"] = current_lr
                    if param_group.get("apply_wd", True):
                        param_group["weight_decay"] = current_wd

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
    
            if accelerator.sync_gradients:

                # EMA update of target encoder
                momentum = linear_ema_momentum(
                    global_step, num_training_steps,
                    args.ema_momentum_start, args.ema_momentum_end,
                )
                # unwrap in case of DDP wrapping
                raw_model = accelerator.unwrap_model(model)
                raw_model.update_target_encoder(momentum)
    
                # Gather loss across GPUs for logging
                loss_gathered = accelerator.gather_for_metrics(accumulated_loss)
                loss_gathered = torch.mean(loss_gathered).item()
                train_losses.append(loss_gathered)
                target_stds.append(raw_model.last_target_std)
                accumulated_loss = 0.0
    
                global_step  += 1
                progress_bar.update(1)

                if args.log_wandb:
                    accelerator.log({
                        "train_loss":    loss_gathered,
                        "learning_rate": current_lr,
                        "weight_decay": current_wd,
                        "ema_momentum":  momentum,
                    }, step=global_step)
    
        epoch_loss = float(np.mean(train_losses))
        epoch_std = float(np.mean(target_stds))
        epoch_time = time.time() - epoch_start
        accelerator.print(f"Loss: {epoch_loss:.4f} | target std: {epoch_std:.4f} "
                          f"| lr: {current_lr:.2e} | ema: {momentum:.5f} | {epoch_time:.0f}s")

        # Plain-text log (no wandb needed). target_std falling toward 0 = collapse.
        if accelerator.is_main_process:
            with open(path_to_log, "a") as f:
                f.write(json.dumps({"epoch": epoch, "loss": epoch_loss, "target_std": epoch_std,
                                    "lr": current_lr, "wd": current_wd, "ema": momentum,
                                    "seconds": round(epoch_time, 1)}) + "\n")

        is_last_epoch = epoch == args.epochs - 1
        if (epoch + 1) % args.save_checkpoint_interval == 0 or is_last_epoch:
            ckpt_dir = os.path.join(path_to_experiment, f"checkpoint_{epoch}")
            accelerator.save_state(output_dir=ckpt_dir)

            # keep only the 2 newest checkpoints to save disk
            if accelerator.is_main_process:
                ckpts = sorted(
                    [d for d in os.listdir(path_to_experiment)
                     if d.startswith("checkpoint_") and d.split("_")[-1].isdigit()],
                    key=lambda d: int(d.split("_")[-1]))
                for old in ckpts[:-2]:
                    shutil.rmtree(os.path.join(path_to_experiment, old), ignore_errors=True)
    
    accelerator.end_training()

if __name__ == "__main__":
    main()