"""
Live demo: I-JEPA masking drawn on a real training photo.

Uses the exact same IJEPAMaskSampler as training (224px image -> 14x14 = 196 patches).
Every run samples a new random mask, just like every training step does.

    .venv\\Scripts\\python.exe demo_masking.py                          # the dog photo
    .venv\\Scripts\\python.exe demo_masking.py --image path\\to\\photo.jpg
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from masking import IJEPAMaskSampler

BLOCK_COLORS = ["#facc15", "#22c55e", "#f97316", "#a855f7"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", default="imgs/example_dog.jpg")
    p.add_argument("--img_size", default=224, type=int)
    p.add_argument("--patch_size", default=16, type=int)
    p.add_argument("--seed", default=None, type=int, help="fix the random mask (optional)")
    args = p.parse_args()
    if args.seed is not None:
        import torch; torch.manual_seed(args.seed)

    S, P = args.img_size, args.patch_size
    g = S // P
    img = Image.open(args.image).convert("RGB")
    w, h = img.size; s = min(w, h)
    img = np.asarray(img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((S, S))) / 255.0

    sampler = IJEPAMaskSampler(img_size=S, patch_size=P, enc_mask_scale=(0.85, 1.0),
                               pred_mask_scale=(0.15, 0.2), nenc=1, npred=4)
    ctx, tgt = sampler.sample(batch_size=1)
    ctx_ids = set(ctx[0, 0].tolist())
    blocks = [tgt[0, b].tolist() for b in range(tgt.shape[1])]
    tgt_ids = set(i for b in blocks for i in b)

    def patch_mask(ids):                                   # (S,S) bool, True on given patches
        m = np.zeros((g, g), bool)
        for i in ids:
            m[i // g, i % g] = True
        return np.kron(m, np.ones((P, P), bool))

    ctx_m, tgt_m = patch_mask(ctx_ids), patch_mask(tgt_ids)
    grey = np.full_like(img, 0.15)

    fig, ax = plt.subplots(1, 3, figsize=(16, 6.2))
    # 1. target encoder input
    ax[0].imshow(img)
    ax[0].set_title(f"1. Full image -> TARGET encoder\n(sees all {g*g} patches, no gradients)", fontsize=11)
    # 2. context encoder input
    ax[1].imshow(np.where(ctx_m[..., None], img, grey))
    ax[1].set_title(f"2. What the CONTEXT encoder sees\n({len(ctx_ids)} visible patches, rest hidden)", fontsize=11)
    # 3. what has to be predicted
    ax[2].imshow(np.where(tgt_m[..., None], img, img * 0.25))
    for b, ids in enumerate(blocks):
        rows, cols = [i // g for i in ids], [i % g for i in ids]
        r0, c0 = min(rows), min(cols)
        ax[2].add_patch(Rectangle((c0 * P - 0.5, r0 * P - 0.5), (max(cols) - c0 + 1) * P, (max(rows) - r0 + 1) * P,
                                  fill=False, ec=BLOCK_COLORS[b % 4], lw=2.5))
        ax[2].text(c0 * P + 2, r0 * P + 9, f"T{b+1}", color=BLOCK_COLORS[b % 4], fontsize=11, fontweight="bold")
    ax[2].set_title(f"3. PREDICTOR must guess the FEATURES\nof these {len(tgt_ids)} target patches (4 blocks)", fontsize=11)
    for a in ax:
        a.set_xticks(np.arange(-0.5, S, P), minor=True); a.set_yticks(np.arange(-0.5, S, P), minor=True)
        a.grid(which="minor", color="white", alpha=0.18, lw=0.6)
        a.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    fig.suptitle("I-JEPA masking on a real training image  (new random mask every run / every training step)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig("work_dir/demo_masking_result.png", dpi=110)
    print(f"context patches: {len(ctx_ids)} | target patches: {len(tgt_ids)} | overlap: {len(ctx_ids & tgt_ids)} "
          f"(must be 0) | saved work_dir/demo_masking_result.png")
    plt.show()


if __name__ == "__main__":
    main()
