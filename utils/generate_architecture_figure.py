"""
generate_architecture_figure.py
Proposed architecture diagram — cancer classification system.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ── Palette ────────────────────────────────────────────────────────────────────
BG       = "#F4F6F9"
NAVY     = "#1A3A5C"
BLUE     = "#2563A8"
BLUE_L   = "#D6E4F7"
RED      = "#C62828"
RED_L    = "#FFEBEE"
TEAL     = "#1565C0"
TEAL_L   = "#E3F2FD"
GREEN    = "#2E7D32"
GREEN_L  = "#E8F5E9"
ORANGE   = "#E65100"
ORANGE_L = "#FFF3E0"
GREY     = "#546E7A"
GREY_L   = "#ECEFF1"
WHITE    = "#FFFFFF"
DARK     = "#1C2526"
PURPLE   = "#6A1B9A"
PURPLE_L = "#F3E5F5"
AMBER    = "#F57F17"
AMBER_L  = "#FFFDE7"
CYAN     = "#00838F"
CYAN_L   = "#E0F7FA"


def rbox(ax, x, y, w, h, fc, ec=None, lw=1.2, alpha=1.0,
         radius=0.25, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec or fc,
        linewidth=lw, alpha=alpha, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)


def t(ax, x, y, s, fs=8, col=DARK, bold=False,
      ha="center", va="center", zorder=5, ls=1.35):
    ax.text(x, y, s, fontsize=fs, color=col,
            fontweight="bold" if bold else "normal",
            ha=ha, va=va, linespacing=ls, zorder=zorder)


def arr(ax, x0, y0, x1, y1, col=GREY, lw=1.6, ms=12):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=col,
                                lw=lw, mutation_scale=ms), zorder=6)


# ── Figure ────────────────────────────────────────────────────────────────────
W, H = 20, 12
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W); ax.set_ylim(0, H)
ax.axis("off")
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

# ── Title ──────────────────────────────────────────────────────────────────────
t(ax, W/2, 11.65, "Proposed Architecture — Cancer Image Classification System",
  fs=15, col=DARK, bold=True)
t(ax, W/2, 11.25, "Multi-dataset  ·  Multi-architecture  ·  Transfer Learning  ·  Custom Classification Head",
  fs=9.5, col=GREY)

# =============================================================================
# LEFT — Input datasets
# =============================================================================
DS = [
    ("Breast\nHistopathology", "BreaKHis · 2 classes\n(Benign / Malignant)", PURPLE, PURPLE_L, 9.10),
    ("Skin\nDermoscopy",       "HAM10000 · 7 classes\n(Lesion types)",        AMBER,  AMBER_L,  7.00),
    ("Lung\nHistopathology",   "LC25000 · 3 classes\n(ACA / N / SCC)",        CYAN,   CYAN_L,   4.90),
]

for name, sub, dc, dl, cy in DS:
    # shadow
    rbox(ax, 0.22, cy - 0.60, 2.20, 1.20, fc="#C8CDD2", ec="none", radius=0.22)
    # body
    rbox(ax, 0.15, cy - 0.67, 2.20, 1.20, fc=dl, ec=dc, lw=1.6, radius=0.22)
    # header
    rbox(ax, 0.15, cy + 0.20, 2.20, 0.33, fc=dc, ec=dc, radius=0.20)
    t(ax, 1.25, cy + 0.36, name, fs=8, col=WHITE, bold=True)
    t(ax, 1.25, cy - 0.17, sub,  fs=7.5, col=dc)

t(ax, 1.25, 3.60, "Input Images  (224 × 224 px)", fs=8, col=GREY)

# Brace
for yy in [3.90, 7.05, 9.45]:
    ax.plot([2.40, 2.55], [yy, yy], color=GREY, lw=1.4, zorder=5)
ax.plot([2.40, 2.40], [3.90, 9.45], color=GREY, lw=1.4, zorder=5)
ax.plot([2.40, 2.55], [6.75, 6.75], color=GREY, lw=1.4, zorder=5)

# =============================================================================
# PREPROCESSING
# =============================================================================
PP_X, PP_Y, PP_W, PP_H = 2.80, 2.80, 2.30, 7.40
rbox(ax, PP_X+0.07, PP_Y-0.07, PP_W, PP_H, fc="#C8CDD2", ec="none", radius=0.28)
rbox(ax, PP_X, PP_Y, PP_W, PP_H, fc=WHITE, ec=BLUE, lw=1.8, radius=0.28)
rbox(ax, PP_X, PP_Y+PP_H-0.60, PP_W, 0.60, fc=BLUE, ec=BLUE, radius=0.26)
t(ax, PP_X+PP_W/2, PP_Y+PP_H-0.30, "Preprocessing", fs=11, col=WHITE, bold=True)

steps = [
    ("Hair Removal",          "morphological black-hat"),
    ("CT Windowing",          "1–99 percentile clipping"),
    ("Color Normalization",   "percentile-based"),
    ("Data Augmentation",     "flip · rotate · jitter"),
    ("Resize  224 × 224",     "bilinear interpolation"),
    ("ImageNet Normalize",    "μ=[.485,.456,.406]"),
    ("Class Balancing",       "WeightedRandomSampler"),
]
for i, (s1, s2) in enumerate(steps):
    yp = PP_Y + PP_H - 1.05 - i * 0.76
    rbox(ax, PP_X+0.12, yp-0.26, PP_W-0.24, 0.50,
         fc=BLUE_L, ec=BLUE, lw=0.7, radius=0.14)
    t(ax, PP_X+PP_W/2, yp+0.00, s1, fs=8, col=NAVY, bold=True)
    t(ax, PP_X+PP_W/2, yp-0.17, s2, fs=6.8, col=GREY)

t(ax, PP_X+PP_W/2, PP_Y+0.30, "Balanced\nData", fs=8, col=BLUE, bold=True)

# Arrow: datasets → preprocessing
arr(ax, 2.57, 6.75, 2.78, 6.75, col=BLUE, lw=2.2)

# Arrow: preprocessing → model box
arr(ax, PP_X+PP_W+0.03, 6.75, 5.58, 6.75, col=NAVY, lw=2.2)

# =============================================================================
# MAIN DASHED CONTAINER
# =============================================================================
MB_X, MB_Y, MB_W, MB_H = 5.62, 0.50, 11.80, 10.30
rbox(ax, MB_X, MB_Y, MB_W, MB_H, fc="none", ec=NAVY, lw=2.0,
     ls="--", radius=0.35, zorder=1)
rbox(ax, MB_X+0.15, MB_Y+MB_H-0.65, MB_W-0.30, 0.62,
     fc=NAVY, ec=NAVY, radius=0.28)
t(ax, MB_X+MB_W/2, MB_Y+MB_H-0.34, "Cancer Classification Model",
  fs=12, col=WHITE, bold=True)

# =============================================================================
# THREE MODEL COLUMNS
# =============================================================================
MODELS = [
    {
        "name": "ResNet50", "col": RED, "light": RED_L,
        "params": "25.6 M params  |  50 layers",
        "key": "Residual Connections",
        "layers": [
            "Conv 7×7, stride 2  (64-d)",
            "Residual Block ×3  (256-d)",
            "Residual Block ×4  (512-d)",
            "Residual Block ×6  (1024-d)",
            "Residual Block ×3  (2048-d)",
            "Global Avg Pool  →  2048-d",
        ],
    },
    {
        "name": "DenseNet201", "col": TEAL, "light": TEAL_L,
        "params": "20.0 M params  |  201 layers",
        "key": "Dense Connections",
        "layers": [
            "Conv 7×7, stride 2  (64-d)",
            "Dense Block 1  (6 layers)",
            "Dense Block 2  (12 layers)",
            "Dense Block 3  (48 layers)",
            "Dense Block 4  (32 layers)",
            "Global Avg Pool  →  1920-d",
        ],
    },
    {
        "name": "MobileNetV2", "col": GREEN, "light": GREEN_L,
        "params": "3.4 M params  |  53 layers",
        "key": "Depthwise Separable Conv",
        "layers": [
            "Conv 3×3, stride 2  (32-d)",
            "Inverted Residual ×2  (t=1)",
            "Inverted Residual ×3  (t=6)",
            "Inverted Residual ×4  (t=6)",
            "Inverted Residual ×3  (t=6)",
            "Global Avg Pool  →  1280-d",
        ],
    },
]

col_w  = 3.40
col_gap = 0.25
cx0    = MB_X + 0.30

for i, m in enumerate(MODELS):
    cx = cx0 + i * (col_w + col_gap)
    ctop = MB_Y + MB_H - 0.78
    cbot = MB_Y + 2.55
    ch   = ctop - cbot

    # shadow + body
    rbox(ax, cx+0.07, cbot-0.07, col_w, ch, fc="#C8CDD2", ec="none", radius=0.25)
    rbox(ax, cx, cbot, col_w, ch, fc=WHITE, ec=m["col"], lw=1.6, radius=0.25)

    # header
    rbox(ax, cx, ctop-0.58, col_w, 0.58, fc=m["col"], ec=m["col"], radius=0.23)
    t(ax, cx+col_w/2, ctop-0.29, m["name"], fs=12, col=WHITE, bold=True)

    # chips
    rbox(ax, cx+0.10, ctop-1.00, col_w-0.20, 0.34,
         fc=m["light"], ec=m["col"], lw=0.8, radius=0.12)
    t(ax, cx+col_w/2, ctop-0.83, m["params"], fs=7.5, col=m["col"], bold=True)

    rbox(ax, cx+0.10, ctop-1.44, col_w-0.20, 0.36,
         fc=m["col"], ec=m["col"], alpha=0.18, radius=0.12)
    t(ax, cx+col_w/2, ctop-1.26, m["key"], fs=8.5, col=m["col"], bold=True)

    t(ax, cx+col_w/2, ctop-1.72,
      "ImageNet Pre-trained Backbone", fs=7, col=GREY)

    # layers
    n = len(m["layers"])
    ltop = ctop - 1.90
    lbot = cbot + 0.18
    lh   = (ltop - lbot - 0.06*(n-1)) / n

    for j, lbl in enumerate(m["layers"]):
        ly = ltop - (j+1)*lh - j*0.06
        is_pool = "Pool" in lbl
        fc_l = m["col"] if is_pool else m["light"]
        tc_l = WHITE if is_pool else NAVY
        alpha_l = 1.0 if is_pool else 0.60 + 0.06*(n-j)/n
        rbox(ax, cx+0.12, ly, col_w-0.24, lh-0.02,
             fc=fc_l, ec=m["col"], lw=0.7, radius=0.13, alpha=alpha_l)
        t(ax, cx+col_w/2, ly+(lh-0.02)/2, lbl, fs=8, col=tc_l)

    # arrow down into head
    arr(ax, cx+col_w/2, cbot, cx+col_w/2, cbot-0.08, col=ORANGE, lw=1.8)

# =============================================================================
# SHARED HEAD
# =============================================================================
HD_X = MB_X + 0.25
HD_Y = MB_Y + 0.18
HD_W = MB_W - 0.50
HD_H = 2.25

rbox(ax, HD_X+0.07, HD_Y-0.07, HD_W, HD_H, fc="#C8CDD2", ec="none", radius=0.28)
rbox(ax, HD_X, HD_Y, HD_W, HD_H, fc=ORANGE_L, ec=ORANGE, lw=1.8, radius=0.28)
rbox(ax, HD_X, HD_Y+HD_H-0.52, HD_W, 0.52, fc=ORANGE, ec=ORANGE, radius=0.26)
t(ax, HD_X+HD_W/2, HD_Y+HD_H-0.26,
  "Shared Classification Head  (fine-tuned per dataset)",
  fs=10, col=WHITE, bold=True)

head_layers = [
    ("Dropout\n(p=0.4)",   WHITE, ORANGE),
    ("Linear\nin→256",     WHITE, ORANGE),
    ("ReLU",               WHITE, ORANGE),
    ("Dropout\n(p=0.3)",   WHITE, ORANGE),
    ("Linear\n256→N",      WHITE, RED),
]
n_h   = len(head_layers)
pill_gap = 0.18
pill_w   = (HD_W - 0.60 - pill_gap*(n_h-1)) / n_h
pill_y   = HD_Y + 0.20
pill_h   = 0.88

for k, (lbl, tc, fc) in enumerate(head_layers):
    px = HD_X + 0.28 + k*(pill_w+pill_gap)
    rbox(ax, px, pill_y, pill_w, pill_h,
         fc=fc, ec=ORANGE, lw=1.2, radius=0.18, alpha=0.90)
    t(ax, px+pill_w/2, pill_y+pill_h/2, lbl, fs=8.5, col=WHITE, bold=True)
    if k < n_h - 1:
        arr(ax, px+pill_w+0.01, pill_y+pill_h/2,
            px+pill_w+pill_gap-0.01, pill_y+pill_h/2,
            col=ORANGE, lw=1.3, ms=10)

# =============================================================================
# RIGHT — Output
# =============================================================================
OUT_X = MB_X + MB_W + 0.35
OUT_Y = 5.30
OUT_W = 1.55
OUT_H = 2.50

rbox(ax, OUT_X+0.07, OUT_Y-0.07, OUT_W, OUT_H, fc="#C8CDD2", ec="none", radius=0.30)
rbox(ax, OUT_X, OUT_Y, OUT_W, OUT_H, fc=GREEN_L, ec=GREEN, lw=2.0, radius=0.30)
rbox(ax, OUT_X, OUT_Y+OUT_H-0.55, OUT_W, 0.55, fc=GREEN, ec=GREEN, radius=0.28)
t(ax, OUT_X+OUT_W/2, OUT_Y+OUT_H-0.28, "Predicted\nClass", fs=9.5, col=WHITE, bold=True)
t(ax, OUT_X+OUT_W/2, OUT_Y+1.00, "Top-1 Label\n+ Confidence %", fs=8, col=GREEN)
t(ax, OUT_X+OUT_W/2, OUT_Y+0.28, "< 100 ms\nInference", fs=7.5, col=GREY)

# Arrow: model → output
arr(ax, MB_X+MB_W+0.03, 6.75, OUT_X-0.03, OUT_Y+OUT_H/2,
    col=GREEN, lw=2.2, ms=13)
t(ax, MB_X+MB_W+0.19, 7.15, "Softmax\nProbabilities", fs=7.5, col=GREEN)

# Performance Metrics label
t(ax, OUT_X+OUT_W/2, OUT_Y+OUT_H+0.20, "Performance\nMetrics",
  fs=7.5, col=GREEN)

# =============================================================================
# PERFORMANCE EVALUATION BAR
# =============================================================================
PE_X = MB_X + 0.10
PE_Y = 0.05
PE_W = MB_W - 0.20
PE_H = 0.43

rbox(ax, PE_X, PE_Y, PE_W, PE_H, fc=GREY_L, ec=GREY, lw=1.2, radius=0.18)
t(ax, PE_X+0.55, PE_Y+PE_H/2, "Performance Evaluation:",
  fs=8.5, col=GREY, bold=True, ha="left")

metrics = ["Accuracy", "Precision", "Recall", "F1-Score",
           "ROC-AUC", "Cohen's Kappa", "Confusion Matrix"]
for k, m in enumerate(metrics):
    tx = PE_X + 2.55 + k * 1.35
    t(ax, tx, PE_Y+PE_H/2, f"• {m}", fs=8, col=DARK, ha="left")

arr(ax, MB_X+MB_W/2, MB_Y+0.02, MB_X+MB_W/2, PE_Y+PE_H+0.01, col=GREY, lw=1.2)

# =============================================================================
# CHECKPOINT FEEDBACK LOOP
# =============================================================================
CK_X = MB_X + MB_W*0.55
CK_Y = MB_Y + MB_H + 0.12
CK_W = 3.20
CK_H = 0.52

rbox(ax, CK_X, CK_Y, CK_W, CK_H, fc=BLUE_L, ec=BLUE, lw=1.3, radius=0.20)
t(ax, CK_X+CK_W/2, CK_Y+CK_H/2,
  "Model Checkpoints  (best val. accuracy saved)",
  fs=8, col=BLUE)

# Curved arrow: output → checkpoint
ax.annotate("", xy=(CK_X+CK_W, CK_Y+CK_H/2),
            xytext=(OUT_X+OUT_W/2, OUT_Y+OUT_H+0.03),
            arrowprops=dict(arrowstyle="-|>", color=BLUE,
                            lw=1.5, mutation_scale=11,
                            connectionstyle="arc3,rad=-0.40"),
            zorder=6)
t(ax, OUT_X+OUT_W/2+0.35, OUT_Y+OUT_H+0.55, "Model\nUpdates", fs=7.5, col=BLUE)

# Arrow: checkpoint → model container (top)
arr(ax, CK_X, CK_Y+CK_H/2, MB_X+MB_W*0.55, CK_Y+CK_H/2, col=BLUE, lw=1.5)
arr(ax, MB_X+MB_W*0.55, CK_Y, MB_X+MB_W*0.55, MB_Y+MB_H+0.01, col=BLUE, lw=1.5)

# =============================================================================
out_dir  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "architecture_overview.png")
fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
print(f"Saved -> {out_path}")
