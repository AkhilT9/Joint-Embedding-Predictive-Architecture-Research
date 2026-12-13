"""
Generates the I-JEPA diagrams used in the README:

    imgs/jepa_architecture.png   - high level architecture (context / target / predictor)
    imgs/jepa_layerwise_flow.png - layer-by-layer tensor flow with shapes (matches model.py)
    imgs/mae_vs_jepa.png         - side-by-side training flow of MAE vs I-JEPA

Run:  python imgs/make_diagrams.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

EXAMPLE_IMG = plt.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), "example_dog.jpg"))

OUT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- palette
INK = "#1f2937"
MUTED = "#6b7280"
LINE = "#9ca3af"
C = dict(  # (edge, fill)
    img=("#475569", "#f1f5f9"),
    ctx=("#2563eb", "#dbeafe"),
    tgt=("#dc2626", "#fee2e2"),
    pred=("#7c3aed", "#ede9fe"),
    loss=("#d97706", "#fef3c7"),
    mae=("#059669", "#d1fae5"),
    gray=("#6b7280", "#f3f4f6"),
)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


# ---------------------------------------------------------------- helpers
def canvas(w, h, title=None, subtitle=None):
    fig = plt.figure(figsize=(w, h), dpi=150, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    if title:
        ax.text(0.4, h - 0.45, title, fontsize=18, fontweight="bold", color=INK, va="top")
    if subtitle:
        ax.text(0.4, h - 0.95, subtitle, fontsize=10.5, color=MUTED, va="top")
    return fig, ax


def box(ax, x, y, w, h, title, body=None, kind="gray", fs=10.5, bfs=8.8, dashed=False, align="center"):
    """x, y = lower-left corner."""
    ec, fc = C[kind]
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                       fc=fc, ec=ec, lw=1.6, ls="--" if dashed else "-", zorder=3)
    ax.add_patch(p)
    cx = x + w / 2 if align == "center" else x + 0.15
    ha = "center" if align == "center" else "left"
    if body:
        ax.text(cx, y + h - 0.16, title, ha=ha, va="top", fontsize=fs, fontweight="bold", color=ec, zorder=4)
        ax.text(cx, y + h - 0.16 - fs * 0.030, body, ha=ha, va="top", fontsize=bfs, color=INK,
                zorder=4, linespacing=1.35)
    else:
        ax.text(cx, y + h / 2, title, ha=ha, va="center", fontsize=fs, fontweight="bold", color=ec, zorder=4)
    return p


def arrow(ax, p1, p2, color=LINE, lw=1.6, ls="-", rad=0.0, head=12, text=None, tpos=0.5,
          toff=(0, 0.12), tcolor=None, tfs=8.5):
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=head, color=color, lw=lw,
                        ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=2, shrinkA=2, shrinkB=2)
    ax.add_patch(a)
    if text:
        tx = p1[0] + (p2[0] - p1[0]) * tpos + toff[0]
        ty = p1[1] + (p2[1] - p1[1]) * tpos + toff[1]
        ax.text(tx, ty, text, ha="center", va="bottom", fontsize=tfs, color=tcolor or MUTED,
                zorder=5, bbox=dict(fc="white", ec="none", pad=1.0))


def elbow(ax, pts, color=LINE, lw=1.6, ls="-", head=12):
    """polyline through pts with an arrowhead on the last segment."""
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=2, solid_capstyle="round")
    arrow(ax, pts[-2], pts[-1], color, lw=lw, ls=ls, head=head)


def shape_tag(ax, x, y, text, color=MUTED, ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=8.3, color=color, family="monospace", zorder=5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#e5e7eb", lw=0.8))


# example mask on the 14x14 grid (1 context block minus 4 target blocks)
def example_mask(g=14):
    grid = np.zeros((g, g), int)
    grid[0:13, 1:14] = 1                                   # context block (~86%)
    for r, c, h, w in [(1, 2, 5, 6), (2, 8, 6, 5), (7, 1, 6, 5), (8, 7, 5, 6)]:
        grid[r:r + h, c:c + w] = 2                         # 4 target blocks (~15-20% each)
    return grid


def draw_grid(ax, x, y, size, grid, colors):
    g = grid.shape[0]
    s = size / g
    for r in range(g):
        for c in range(g):
            ax.add_patch(Rectangle((x + c * s, y + size - (r + 1) * s), s, s, fc=colors[grid[r, c]],
                                   ec="white", lw=0.5, zorder=3))


def draw_image(ax, x, y, size, label="224×224×3"):
    """real example photo (Imagenette 'English springer'), square-cropped into imgs/example_dog.jpg."""
    ax.imshow(EXAMPLE_IMG, extent=(x, x + size, y, y + size), zorder=3, interpolation="bilinear")
    ax.add_patch(Rectangle((x, y), size, size, fc="none", ec=C["img"][0], lw=1.4, zorder=5))
    if label:
        ax.text(x + size / 2, y - 0.18, label, ha="center", va="top", fontsize=8.5, color=MUTED)


def legend_row(ax, x, y, items):
    for color, label in items:
        ax.add_patch(Rectangle((x, y - 0.09), 0.22, 0.18, fc=color, ec="none"))
        ax.text(x + 0.3, y, label, va="center", fontsize=8.8, color=INK)
        x += 0.45 + len(label) * 0.075


# =====================================================================
# 1. ARCHITECTURE OVERVIEW
# =====================================================================
def fig_architecture():
    W, H = 17, 8.6
    fig, ax = canvas(W, H, "I-JEPA Architecture",
                     "Predict the target encoder's representations of hidden blocks from a visible context block "
                     "- no pixels are reconstructed.  (ViT-B/16, 224×224 input, 14×14 = 196 patches)")

    mask_colors = {0: "#e5e7eb", 1: "#93c5fd", 2: "#fca5a5"}
    grid = example_mask()

    # input + mask sampler
    draw_image(ax, 0.5, 3.4, 1.9, "image x  (B,3,224,224)")
    box(ax, 2.9, 3.05, 2.4, 2.6, "Mask sampler", " ", "gray")
    draw_grid(ax, 3.35, 3.25, 1.5, grid, mask_colors)
    arrow(ax, (2.45, 4.35), (2.9, 4.35))
    legend_row(ax, 2.95, 2.75, [("#93c5fd", "context"), ("#fca5a5", "target")])

    # ---- context branch (top)
    yC = 5.75
    box(ax, 6.2, yC, 3.0, 1.55, "Context Encoder  fθ",
        "ViT-B/16 · 12 blocks · 768-d\nsees ONLY context patches\n(no mask tokens)", "ctx")
    box(ax, 10.15, yC, 3.0, 1.55, "Predictor  gφ",
        "narrow ViT · 6 blocks · 384-d\ninput: context tokens +\nmask token @ each target pos", "pred")
    arrow(ax, (5.3, 5.0), (6.2, 6.5), C["ctx"][0], text="context patches", tpos=0.42, toff=(-0.15, 0.12))
    arrow(ax, (9.2, yC + 0.78), (10.15, yC + 0.78), C["ctx"][0], text="s_x  (B,Nc,768)", toff=(0, 0.1))
    ax.text(11.65, yC - 0.12, "target_ids (positions only) ↑", ha="center", va="top", fontsize=8.5, color=C["tgt"][0])

    # ---- target branch (bottom)
    yT = 1.35
    box(ax, 6.2, yT, 3.0, 1.55, "Target Encoder  fθ̄",
        "ViT-B/16 · 12 blocks · 768-d\nsees the FULL image\nno gradients (EMA copy)", "tgt")
    box(ax, 10.15, yT + 0.3, 3.0, 0.95, "Gather target tokens", "index target_ids from 196 tokens", "tgt",
        fs=10, bfs=8.5)
    arrow(ax, (5.3, 3.7), (6.2, 2.3), C["tgt"][0], text="all 196 patches", tpos=0.42, toff=(-0.2, -0.05))
    arrow(ax, (9.2, yT + 0.78), (10.15, yT + 0.78), C["tgt"][0], text="(B,196,768)", toff=(0, 0.1))
    arrow(ax, (11.65, 3.05), (11.65, yC - 0.3), C["tgt"][0], ls=":", lw=1.3)

    # EMA
    arrow(ax, (7.7, yC - 0.05), (7.7, yT + 1.6), "#64748b", lw=2, ls="--",
          text="EMA:  θ̄ ← m·θ̄ + (1-m)·θ\nm: 0.996 → 1.0", tpos=0.5, toff=(0, -0.3), tcolor=INK, tfs=8.8)

    # ---- loss
    box(ax, 14.1, 3.45, 2.5, 1.75, "Loss",
        "Smooth-L1( ŝ_y , sg(s_y) )\naveraged over all\n4 target blocks", "loss")
    arrow(ax, (13.15, yC + 0.78), (14.6, 5.2), C["pred"][0], rad=-0.2, text="ŝ_y  (B,M,768)",
          tpos=0.45, toff=(0.35, 0.05))
    arrow(ax, (13.15, yT + 0.78), (14.6, 3.45), C["tgt"][0], rad=0.2, text="s_y  (B,M,768)",
          tpos=0.45, toff=(0.35, -0.25))
    ax.text(15.35, 3.25, "stop-grad on s_y", ha="center", va="top", fontsize=8.5, color=C["tgt"][0],
            style="italic")

    # gradient note
    ax.text(15.35, 6.35, "∇ flows into\nfθ and gφ only", ha="center", va="center", fontsize=9, color=INK,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C["loss"][0], lw=1))

    ax.text(0.4, 0.35, "M = 4 × Nt target tokens (all 4 blocks flattened into one predictor pass).  "
            "Nc and Nt vary per batch; samples are truncated to the batch minimum.",
            fontsize=8.8, color=MUTED)
    fig.savefig(os.path.join(OUT, "jepa_architecture.png"), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# =====================================================================
# 2. LAYER-WISE FLOW
# =====================================================================
def fig_layerwise():
    W, H = 18, 13.2
    fig, ax = canvas(W, H, "I-JEPA  -  Layer-wise Forward Flow",
                     "One training step, as implemented in model.py.  B = batch, Nc = context tokens, "
                     "M = 4·Nt target tokens, D = 768 (encoder), P = 384 (predictor)")

    colw, bh, gap = 4.6, 0.82, 0.38
    cols = {"ctx": 0.5, "pred": 6.15, "tgt": 11.8}
    top = H - 1.75

    def column(key, kind, header, steps):
        x = cols[key]
        ax.text(x + colw / 2, top, header, ha="center", va="center", fontsize=13, fontweight="bold",
                color=C[kind][0])
        y = top - 0.4
        centers = []
        for i, (title, body, shape, k2) in enumerate(steps):
            h = bh if not body or body.count("\n") < 1 else bh + 0.22 * body.count("\n")
            y -= h
            box(ax, x, y, colw, h, title, body, k2 or kind, fs=9.8, bfs=8.3)
            centers.append((x + colw / 2, y, y + h))
            if shape:
                shape_tag(ax, x + colw - 0.08, y - gap / 2, shape, C[k2 or kind][0], ha="right")
            if i:
                arrow(ax, (x + colw / 2, centers[i - 1][1]), (x + colw / 2, y + h), C[kind][0], head=10)
            y -= gap
        return centers

    blk = "LN → MHSA → +res → LN → MLP(GELU) → +res"
    ctx = column("ctx", "ctx", "① Context Encoder  fθ  (trained)", [
        ("Input image", "x", "(B, 3, 224, 224)", "img"),
        ("PatchEmbed", "Conv2d 3→768, k=16, s=16 · flatten", "(B, 196, 768)", None),
        ("+ 2D sin-cos pos-embed", "fixed (requires_grad=False)", "(B, 196, 768)", None),
        ("Gather context_ids", "keep only visible context patches", "(B, Nc, 768)", None),
        ("12 × EncoderBlock", blk + "\n12 heads × 64-d · MLP 768→3072→768", "(B, Nc, 768)", None),
        ("LayerNorm", "→ context representations s_x", "(B, Nc, 768)", None),
    ])
    pred = column("pred", "pred", "② Predictor  gφ  (trained)", [
        ("input_proj", "Linear 768 → 384", "(B, Nc, 384)", None),
        ("+ pos-embed @ context_ids", "384-d 2D sin-cos", "(B, Nc, 384)", None),
        ("Target queries", "mask_token (learned) + pos-embed @ target_ids", "(B, M, 384)", "tgt"),
        ("Concat [ctx ; queries]", "sequence of context + target-query tokens", "(B, Nc+M, 384)", None),
        ("6 × EncoderBlock", blk + "\n12 heads × 32-d · MLP 384→1536→384", "(B, Nc+M, 384)", None),
        ("LayerNorm · keep last M", "drop context tokens, keep target queries", "(B, M, 384)", None),
        ("output_proj", "Linear 384 → 768  → prediction ŝ_y", "(B, M, 768)", None),
    ])
    tgt = column("tgt", "tgt", "③ Target Encoder  fθ̄  (EMA, no_grad)", [
        ("Input image", "same x, NOT masked", "(B, 3, 224, 224)", "img"),
        ("PatchEmbed", "Conv2d 3→768, k=16, s=16", "(B, 196, 768)", None),
        ("+ 2D sin-cos pos-embed", "all 196 positions", "(B, 196, 768)", None),
        ("12 × EncoderBlock", blk + "\nsame arch as fθ, weights = EMA(θ)", "(B, 196, 768)", None),
        ("LayerNorm", "full-image representations", "(B, 196, 768)", None),
        ("Gather target_ids", "→ targets s_y (detached)", "(B, M, 768)", None),
    ])

    # cross-column links
    c_last = ctx[-1]
    p_first = pred[0]
    xs_x = (cols["ctx"] + colw + cols["pred"]) / 2 + 0.2
    c_mid, p_mid = (c_last[1] + c_last[2]) / 2, (p_first[1] + p_first[2]) / 2
    elbow(ax, [(cols["ctx"] + colw, c_mid), (xs_x, c_mid), (xs_x, p_mid), (cols["pred"], p_mid)], C["ctx"][0])
    ax.text(xs_x + 0.08, (c_mid + p_mid) / 2, "s_x", fontsize=9, color=C["ctx"][0], fontweight="bold",
            va="center", ha="left", bbox=dict(fc="white", ec="none", pad=1))

    # loss box
    ly = 0.55
    lx, lw_ = 6.15, 4.6
    box(ax, lx, ly, lw_, 1.25, "④ Loss  &  updates",
        "L = SmoothL1( ŝ_y , sg(s_y) )\nbackprop → θ, φ   ·   AdamW + cosine LR, WD 0.04→0.4\n"
        "EMA:  θ̄ ← m θ̄ + (1-m) θ ,  m 0.996 → 1.0", "loss", bfs=8.3)
    p_last, t_last = pred[-1], tgt[-1]
    arrow(ax, (cols["pred"] + colw / 2, p_last[1]), (lx + lw_ / 2, ly + 1.25), C["pred"][0], text="ŝ_y",
          toff=(0.25, -0.05))
    xsy = cols["tgt"] + 0.5
    elbow(ax, [(xsy, t_last[1]), (xsy, ly + 0.62), (lx + lw_, ly + 0.62)], C["tgt"][0])
    ax.text(xsy + 0.1, (t_last[1] + ly + 0.62) / 2, "s_y  (stop-grad)", fontsize=9, color=C["tgt"][0],
            fontweight="bold", va="center")
    # gradient path: loss -> back up into the context encoder
    xg, yg = cols["ctx"] + colw + 0.3, c_last[1] - 0.6
    elbow(ax, [(lx, ly + 0.3), (xg, ly + 0.3), (xg, yg), (cols["ctx"] + colw / 2, yg),
               (cols["ctx"] + colw / 2, c_last[1])], C["loss"][0], ls="--")
    ax.text(cols["ctx"] + 0.1, yg - 0.28, "∇ backprop into θ (and φ)", fontsize=8.8, color=C["loss"][0],
            fontweight="bold", va="center", bbox=dict(fc="white", ec="none", pad=1))

    # EncoderBlock detail inset (bottom-left)
    ix, iy = 0.5, 0.45
    box(ax, ix, iy, 4.6, 1.45, "EncoderBlock (pre-norm)",
        "x = x + Attn( LN(x) )      Attn: qkv Linear D→3D, SDPA, proj D→D\n"
        "x = x + MLP( LN(x) )       MLP: D→4D, GELU, 4D→D\n"
        "init: proj & fc2 scaled by 1/√(2·layer)", "gray", fs=9.5, bfs=7.9, align="left")

    # masking inset (bottom-right)
    mask_colors = {0: "#e5e7eb", 1: "#93c5fd", 2: "#fca5a5"}
    draw_grid(ax, 13.0, 0.4, 1.5, example_mask(), mask_colors)
    ax.text(14.7, 1.75, "IJEPAMaskSampler", fontsize=9.5, fontweight="bold", color=INK, va="top")
    ax.text(14.7, 1.45,"context_ids  (B, Nc)  blue\ntarget_ids   (B, 4·Nt) red\n"
            "targets removed from context", fontsize=8.2, color=INK, va="top", family="monospace",
            linespacing=1.4)

    fig.savefig(os.path.join(OUT, "jepa_layerwise_flow.png"), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# =====================================================================
# 3. MAE vs I-JEPA
# =====================================================================
def fig_compare():
    W, H = 18, 12.2
    fig, ax = canvas(W, H, "MAE  vs  I-JEPA  -  Training Flow",
                     "Same backbone (ViT-B/16 on ImageNet-1K, no labels). The difference is WHAT is predicted: "
                     "pixels vs. representations.")

    rng = np.random.default_rng(3)

    # ---------- MAE lane
    y0 = 7.0
    ax.add_patch(FancyBboxPatch((0.3, y0 - 0.45), W - 0.6, 3.75, boxstyle="round,pad=0,rounding_size=0.2",
                                fc="#f0fdf4", ec=C["mae"][0], lw=1.2, zorder=1))
    ax.text(0.55, y0 + 3.05, "MAE  (Masked Autoencoder)  -  predict PIXELS", fontsize=13, fontweight="bold",
            color=C["mae"][0], va="center")

    draw_image(ax, 0.7, y0 + 0.35, 1.6, "image")
    g = np.zeros((14, 14), int)
    vis = rng.choice(196, 49, replace=False)
    g.flat[vis] = 1
    draw_grid(ax, 2.85, y0 + 0.35, 1.6, g, {0: "#d1d5db", 1: "#6ee7b7"})
    ax.text(3.65, y0 + 0.17, "random 75% mask\n49 visible / 147 hidden", ha="center", va="top", fontsize=8.3,
            color=MUTED)
    arrow(ax, (2.35, y0 + 1.15), (2.85, y0 + 1.15))

    box(ax, 5.0, y0 + 0.1, 3.0, 2.1, "Encoder", "ViT-B/16 · 12 blocks · 768\nvisible 49 + CLS tokens\n"
        "(masked patches dropped)", "mae")
    box(ax, 8.75, y0 + 0.1, 3.2, 2.1, "Decoder", "Linear 768→512\n+ mask tokens, unshuffle\n"
        "8 blocks · 512-d · 16 heads\nall 196 positions", "mae")
    box(ax, 12.7, y0 + 0.1, 2.0, 2.1, "Pixel head", "Linear 512→768\n= 16·16·3\npixels / patch", "mae")
    box(ax, 15.3, y0 + 0.1, 2.25, 2.1, "Loss", "MSE on pixels\nmasked patches\nonly (147)", "loss")
    arrow(ax, (4.5, y0 + 1.15), (5.0, y0 + 1.15), C["mae"][0])
    arrow(ax, (8.0, y0 + 1.15), (8.75, y0 + 1.15), C["mae"][0], text="(B,50,768)", toff=(0, 0.1))
    arrow(ax, (11.95, y0 + 1.15), (12.7, y0 + 1.15), C["mae"][0], text="(B,196,512)", toff=(0, 0.1))
    arrow(ax, (14.7, y0 + 1.15), (15.3, y0 + 1.15), C["mae"][0])
    ax.text(16.42, y0 - 0.05, "target = raw pixels\n(fixed, cannot collapse)", ha="center", va="top",
            fontsize=8.2, color=MUTED)

    # ---------- I-JEPA lane
    y1 = 2.25
    ax.add_patch(FancyBboxPatch((0.3, y1 - 0.45), W - 0.6, 4.55, boxstyle="round,pad=0,rounding_size=0.2",
                                fc="#f5f3ff", ec=C["pred"][0], lw=1.2, zorder=1))
    ax.text(0.55, y1 + 3.85, "I-JEPA  -  predict REPRESENTATIONS", fontsize=13, fontweight="bold",
            color=C["pred"][0], va="center")

    draw_image(ax, 0.7, y1 + 1.4, 1.6, "image")
    draw_grid(ax, 2.85, y1 + 1.4, 1.6, example_mask(), {0: "#e5e7eb", 1: "#93c5fd", 2: "#fca5a5"})
    ax.text(3.65, y1 + 1.22, "block mask: 1 context\n+ 4 target blocks", ha="center", va="top", fontsize=8.3,
            color=MUTED)
    arrow(ax, (2.35, y1 + 2.2), (2.85, y1 + 2.2))

    box(ax, 5.0, y1 + 2.0, 3.0, 1.6, "Context Encoder", "ViT-B/16 · 12 blocks · 768\ncontext tokens only (Nc)", "ctx")
    box(ax, 8.75, y1 + 2.0, 3.2, 1.6, "Predictor", "Linear 768→384 + mask tokens\n@ target positions\n"
        "6 blocks · 384-d", "pred")
    box(ax, 12.7, y1 + 2.0, 2.0, 1.6, "Out proj", "Linear 384→768\npredicted\nrepresentation", "pred")
    box(ax, 5.0, y1 - 0.15, 3.0, 1.55, "Target Encoder", "EMA of context enc.\nFULL image · no_grad", "tgt")
    box(ax, 8.75, y1 + 0.05, 3.2, 1.15, "Gather targets", "s_y at target ids (B,M,768)", "tgt")
    box(ax, 15.3, y1 + 0.8, 2.25, 2.1, "Loss", "Smooth-L1 in\nembedding space\nstop-grad on s_y", "loss")

    arrow(ax, (4.5, y1 + 2.5), (5.0, y1 + 2.8), C["ctx"][0])
    arrow(ax, (4.5, y1 + 1.8), (5.0, y1 + 0.6), C["tgt"][0])
    arrow(ax, (8.0, y1 + 2.8), (8.75, y1 + 2.8), C["ctx"][0], text="(B,Nc,768)", toff=(0, 0.1))
    arrow(ax, (11.95, y1 + 2.8), (12.7, y1 + 2.8), C["pred"][0], text="(B,M,384)", toff=(0, 0.1))
    arrow(ax, (8.0, y1 + 0.62), (8.75, y1 + 0.62), C["tgt"][0], text="(B,196,768)", toff=(0, 0.1))
    arrow(ax, (14.7, y1 + 2.8), (15.3, y1 + 2.4), C["pred"][0], text="ŝ_y", toff=(0, 0.1))
    arrow(ax, (11.95, y1 + 0.62), (15.3, y1 + 1.3), C["tgt"][0], text="s_y", tpos=0.55, toff=(0, 0.05))
    arrow(ax, (6.5, y1 + 2.0), (6.5, y1 + 1.4), "#64748b", ls="--", lw=1.6)
    ax.text(6.62, y1 + 1.7, "EMA", fontsize=8.5, color="#475569", va="center", fontweight="bold")

    # ---------- comparison table
    rows = [
        ("", "MAE", "I-JEPA"),
        ("Prediction target", "raw pixels of masked patches", "EMA target-encoder embeddings"),
        ("Masking", "random 75% of patches", "1 context block, 4 target blocks (15-20%)"),
        ("2nd network", "decoder 512-d × 8 → pixels", "predictor 384-d × 6 → embeddings"),
        ("Anti-collapse", "not needed (fixed target)", "predictor asymmetry + EMA teacher"),
        ("kNN / linear top-1 *", "50.66% / 74.80%  (800 ep)", "69.98% / 77.74%  (300 ep)"),
    ]
    tx, ty, rh = 0.5, 1.45, 0.255
    cw = [3.2, 6.4, 7.6]
    for i, row in enumerate(rows):
        x = tx
        for j, cell in enumerate(row):
            color = [INK, C["mae"][0], C["pred"][0]][j] if i == 0 else (INK if j else MUTED)
            ax.text(x, ty - i * rh, cell, fontsize=9 if i else 9.5, color=color,
                    fontweight="bold" if i == 0 or j == 0 else "normal", va="center")
            x += cw[j]
    ax.plot([tx, tx + sum(cw) - 0.4], [ty - rh / 2, ty - rh / 2], color="#d1d5db", lw=0.8)
    ax.text(tx, ty - len(rows) * rh - 0.02, "* frozen-feature probes from this repo (100 ImageNet classes, mean-pooled "
            "patch tokens) - see README.", fontsize=7.8, color=MUTED, va="center")

    fig.savefig(os.path.join(OUT, "mae_vs_jepa.png"), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    fig_architecture()
    fig_layerwise()
    fig_compare()
    print("saved to", OUT)
