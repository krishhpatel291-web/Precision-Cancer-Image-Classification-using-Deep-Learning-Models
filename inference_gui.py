#!/usr/bin/env python3
"""
inference_gui.py
Cancer Image Classification — Interactive Inference GUI

Supports all 9 trained models (3 architectures × 3 datasets).
Run:   run_gui.bat            (Windows — uses the correct venv automatically)
  or:  env\Scripts\python inference_gui.py
"""

import os, sys

# ── Environment guard — must run before any other imports ─────────────────────
# If torch is not importable from the current interpreter (e.g. wrong conda env)
# and a project venv exists, relaunch using the venv Python.
_PROJ_ROOT = os.path.dirname(os.path.abspath(__file__))
_VENV_PY   = os.path.join(_PROJ_ROOT, "env", "Scripts", "python.exe")   # Windows
_VENV_PY_U = os.path.join(_PROJ_ROOT, "env", "bin",     "python")       # Unix

def _need_relaunch():
    try:
        import torch   # noqa: F401
        return False
    except ImportError:
        return True
    except Exception:
        return True

if _need_relaunch():
    venv = _VENV_PY if os.path.exists(_VENV_PY) else (_VENV_PY_U if os.path.exists(_VENV_PY_U) else None)
    if venv:
        print(f"[INFO] Relaunching with project venv: {venv}")
        import subprocess
        result = subprocess.run([venv] + sys.argv)
        sys.exit(result.returncode)
    else:
        # No venv found — show a tkinter error and exit
        import tkinter as _tk
        import tkinter.messagebox as _mb
        _r = _tk.Tk(); _r.withdraw()
        _mb.showerror(
            "Environment Error",
            "PyTorch could not be imported from:\n"
            f"  {sys.executable}\n\n"
            "The project virtual environment was not found at:\n"
            f"  {_VENV_PY}\n\n"
            "Fix options:\n"
            "1. Double-click  run_gui.bat  (uses the correct venv)\n"
            "2. Run:  env\\Scripts\\python inference_gui.py\n"
            "3. Install PyTorch in your current environment:\n"
            "   pip install torch torchvision"
        )
        sys.exit(1)
# ──────────────────────────────────────────────────────────────────────────────

import threading, time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageTk

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import CHECKPOINT_DIR, ARCHITECTURES
from models.cnn_models import build_model
from data.preprocessing import get_val_test_transform, PREPROCESS_FNS

# ─── Constants ────────────────────────────────────────────────────────────────

DATASETS = ["breast", "skin", "lung"]

DATASET_CLASSES = {
    "breast": ["benign", "malignant"],
    "skin":   ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
    "lung":   ["lung_aca", "lung_n", "lung_scc"],
}

DATASET_LABELS = {
    "breast": "Breast Histopathology  (BreaKHis)",
    "skin":   "Skin Dermoscopy  (HAM10000)",
    "lung":   "Lung Histopathology  (LC25000)",
}

ARCH_LABELS = {
    "resnet50":     "ResNet50",
    "densenet201":  "DenseNet201",
    "mobilenet_v2": "MobileNetV2",
}

CLASS_META = {
    "benign":    ("Benign Tissue",              "#4CAF50"),
    "malignant": ("Malignant Tumour",           "#E63946"),
    "akiec":     ("Actinic Keratosis",          "#FF9800"),
    "bcc":       ("Basal Cell Carcinoma",       "#E63946"),
    "bkl":       ("Benign Keratosis",           "#4CAF50"),
    "df":        ("Dermatofibroma",             "#9C27B0"),
    "mel":       ("Melanoma",                   "#E63946"),
    "nv":        ("Melanocytic Naevi",          "#2196F3"),
    "vasc":      ("Vascular Lesion",            "#FF5722"),
    "lung_aca":  ("Lung Adenocarcinoma",        "#E63946"),
    "lung_n":    ("Normal Lung Tissue",         "#4CAF50"),
    "lung_scc":  ("Lung Squamous Cell Carc.",   "#FF9800"),
}

BAR_COLORS = {
    "breast": ["#4CAF50", "#E63946"],
    "skin":   ["#FF9800","#E63946","#4CAF50","#9C27B0","#E63946","#2196F3","#FF5722"],
    "lung":   ["#E63946","#4CAF50","#FF9800"],
}

# UI palette
BG       = "#1e2130"
PANEL    = "#252a3d"
ACCENT   = "#4f8ef7"
ACCENT2  = "#6ee7b7"
TEXT     = "#e8eaf0"
SUBTEXT  = "#8a90a8"
SUCCESS  = "#4CAF50"
DANGER   = "#E63946"
WARN     = "#FF9800"
WHITE    = "#ffffff"
CARD     = "#2d3250"

FONT_TITLE  = ("Segoe UI", 18, "bold")
FONT_HEAD   = ("Segoe UI", 13, "bold")
FONT_BODY   = ("Segoe UI", 10)
FONT_SMALL  = ("Segoe UI", 9)
FONT_MONO   = ("Consolas", 9)
FONT_BIG    = ("Segoe UI", 28, "bold")
FONT_MED    = ("Segoe UI", 14, "bold")


# ─── Main Application ─────────────────────────────────────────────────────────

class InferenceApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Cancer Image Classification — Inference")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(1050, 700)

        # State
        self._model       = None
        self._device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._image_path  = None
        self._pil_image   = None
        self._loading     = False
        self._ds_var      = tk.StringVar(value="breast")
        self._arch_var    = tk.StringVar(value="resnet50")

        self._build_ui()
        self._bind_trace()
        self._update_status("Ready — select a dataset, architecture, then load an image.", SUBTEXT)

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self._build_header()
        self._build_body()
        self._build_footer()

    def _build_header(self):
        hdr = tk.Frame(self, bg=PANEL, pady=10)
        hdr.grid(row=0, column=0, sticky="ew")
        hdr.columnconfigure(1, weight=1)

        # Icon placeholder + title
        tk.Label(hdr, text="🔬", font=("Segoe UI Emoji", 28),
                 bg=PANEL, fg=ACCENT).grid(row=0, column=0, rowspan=2,
                                            padx=(18, 10), pady=4)
        tk.Label(hdr, text="Cancer Image Classification",
                 font=FONT_TITLE, bg=PANEL, fg=WHITE,
                 anchor="w").grid(row=0, column=1, sticky="w")
        tk.Label(hdr,
                 text="ResNet50  ·  DenseNet201  ·  MobileNetV2   |   "
                      "Breast  ·  Skin  ·  Lung   |   "
                      f"Device: {str(self._device).upper()}",
                 font=FONT_SMALL, bg=PANEL, fg=SUBTEXT,
                 anchor="w").grid(row=1, column=1, sticky="w")

        # Device badge
        dev_color = ACCENT if self._device.type == "cuda" else WARN
        dev_text  = "GPU" if self._device.type == "cuda" else "CPU"
        tk.Label(hdr, text=f" {dev_text} ", font=("Segoe UI", 10, "bold"),
                 bg=dev_color, fg=WHITE, padx=8, pady=2,
                 relief="flat").grid(row=0, column=2, padx=(0, 16), sticky="e")

    def _build_body(self):
        body = tk.Frame(self, bg=BG)
        body.grid(row=1, column=0, sticky="nsew", padx=12, pady=8)
        body.columnconfigure(0, weight=0, minsize=310)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self._build_left_panel(body)
        self._build_right_panel(body)

    def _build_left_panel(self, parent):
        # ── Scrollable wrapper so content never gets clipped ──────────────────
        outer = tk.Frame(parent, bg=PANEL)
        outer.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(0, weight=1)

        scroll_cv = tk.Canvas(outer, bg=PANEL, highlightthickness=0, bd=0)
        vsb = ttk.Scrollbar(outer, orient="vertical", command=scroll_cv.yview)
        scroll_cv.configure(yscrollcommand=vsb.set)

        scroll_cv.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")

        left = tk.Frame(scroll_cv, bg=PANEL)
        win_id = scroll_cv.create_window((0, 0), window=left, anchor="nw")
        left.columnconfigure(0, weight=1)

        def _on_frame_configure(e):
            scroll_cv.configure(scrollregion=scroll_cv.bbox("all"))

        def _on_canvas_configure(e):
            scroll_cv.itemconfig(win_id, width=e.width)

        left.bind("<Configure>", _on_frame_configure)
        scroll_cv.bind("<Configure>", _on_canvas_configure)

        # Mouse-wheel scrolling
        def _on_wheel(e):
            scroll_cv.yview_scroll(int(-1 * (e.delta / 120)), "units")
        scroll_cv.bind_all("<MouseWheel>", _on_wheel)

        # ── Model selection ───────────────────────────────────────────────────
        self._section(left, "Model Selection", row=0)

        tk.Label(left, text="Dataset", font=FONT_SMALL,
                 bg=PANEL, fg=SUBTEXT).grid(row=1, column=0,
                                             sticky="w", padx=14, pady=(4, 1))
        ds_cb = ttk.Combobox(left, textvariable=self._ds_var,
                              values=[DATASET_LABELS[d] for d in DATASETS],
                              state="readonly", font=FONT_BODY)
        ds_cb.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 3))
        ds_cb.bind("<<ComboboxSelected>>", self._on_ds_change)
        self._ds_cb = ds_cb

        tk.Label(left, text="Architecture", font=FONT_SMALL,
                 bg=PANEL, fg=SUBTEXT).grid(row=3, column=0,
                                             sticky="w", padx=14, pady=(3, 1))
        arch_cb = ttk.Combobox(left, textvariable=self._arch_var,
                                values=list(ARCH_LABELS.values()),
                                state="readonly", font=FONT_BODY)
        arch_cb.grid(row=4, column=0, sticky="ew", padx=12, pady=(0, 4))
        arch_cb.bind("<<ComboboxSelected>>", self._on_arch_change)

        # Checkpoint status
        self._ckpt_label = tk.Label(left, text="No checkpoint loaded",
                                     font=FONT_SMALL, bg=PANEL, fg=SUBTEXT,
                                     wraplength=270, anchor="w", justify="left")
        self._ckpt_label.grid(row=5, column=0, sticky="w", padx=14, pady=(0, 3))

        btn_load = self._btn(left, "Load Model", self._load_model,
                              icon="⬇", bg=ACCENT)
        btn_load.grid(row=6, column=0, sticky="ew", padx=12, pady=(0, 8))
        self._btn_load = btn_load

        # ── Image input ───────────────────────────────────────────────────────
        self._section(left, "Input Image", row=7)

        # Preview canvas — kept compact
        preview_frame = tk.Frame(left, bg="#13161f", bd=1, relief="solid")
        preview_frame.grid(row=8, column=0, padx=12, pady=(4, 4), sticky="ew")
        self._img_canvas = tk.Canvas(preview_frame, width=274, height=160,
                                      bg="#13161f", highlightthickness=0)
        self._img_canvas.pack()
        self._draw_placeholder()

        btn_browse = self._btn(left, "Browse Image…", self._browse_image,
                                icon="📂", bg=CARD)
        btn_browse.grid(row=9, column=0, sticky="ew", padx=12, pady=(0, 3))

        self._img_path_label = tk.Label(left, text="No image selected",
                                         font=FONT_MONO, bg=PANEL, fg=SUBTEXT,
                                         wraplength=270, anchor="w", justify="left")
        self._img_path_label.grid(row=10, column=0, sticky="w", padx=14, pady=(0, 4))

        # ── Predict button ────────────────────────────────────────────────────
        self._section(left, "Run Inference", row=11)
        btn_pred = self._btn(left, "  Predict", self._run_predict,
                              icon="▶", bg="#1a6e3d", font_size=13)
        btn_pred.grid(row=12, column=0, sticky="ew", padx=12, pady=(6, 6))
        self._btn_predict = btn_pred

        # Progress bar
        self._progress = ttk.Progressbar(left, mode="indeterminate", length=274)
        self._progress.grid(row=13, column=0, padx=12, pady=(0, 10), sticky="ew")

    def _build_right_panel(self, parent):
        right = tk.Frame(parent, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        # ── Prediction result card ─────────────────────────────────────────────
        result_card = tk.Frame(right, bg=CARD, bd=0)
        result_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        result_card.columnconfigure(1, weight=1)

        tk.Label(result_card, text="Prediction Result",
                 font=FONT_HEAD, bg=CARD, fg=TEXT,
                 anchor="w").grid(row=0, column=0, columnspan=3,
                                   sticky="w", padx=16, pady=(12, 4))

        # Class icon + name
        self._pred_icon = tk.Label(result_card, text="?",
                                    font=("Segoe UI Emoji", 36),
                                    bg=CARD, fg=SUBTEXT)
        self._pred_icon.grid(row=1, column=0, padx=(16, 8), pady=(4, 12))

        info_frame = tk.Frame(result_card, bg=CARD)
        info_frame.grid(row=1, column=1, sticky="w")

        self._class_label = tk.Label(info_frame, text="—",
                                      font=FONT_BIG, bg=CARD, fg=WHITE)
        self._class_label.pack(anchor="w")

        self._class_desc = tk.Label(info_frame, text="Run a prediction to see results.",
                                     font=FONT_BODY, bg=CARD, fg=SUBTEXT)
        self._class_desc.pack(anchor="w")

        # Confidence badge
        self._conf_badge = tk.Label(result_card, text=" — ",
                                     font=("Segoe UI", 18, "bold"),
                                     bg=CARD, fg=SUBTEXT,
                                     padx=12, pady=4, relief="flat")
        self._conf_badge.grid(row=1, column=2, padx=(8, 16), pady=(4, 12))

        # ── Confidence bar chart ───────────────────────────────────────────────
        chart_frame = tk.Frame(right, bg=BG)
        chart_frame.grid(row=1, column=0, sticky="nsew")
        chart_frame.columnconfigure(0, weight=1)
        chart_frame.rowconfigure(0, weight=1)

        self._fig = Figure(figsize=(7, 4), facecolor=PANEL)
        self._ax  = self._fig.add_subplot(111)
        self._fig.subplots_adjust(left=0.22, right=0.97, top=0.90, bottom=0.12)

        # Create canvas first — _draw_empty_chart() calls self._canvas.draw()
        self._canvas = FigureCanvasTkAgg(self._fig, master=chart_frame)
        self._canvas.get_tk_widget().configure(bg=BG, highlightthickness=0)
        self._canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self._draw_empty_chart()

        # ── Inference details table ────────────────────────────────────────────
        det_frame = tk.Frame(right, bg=CARD)
        det_frame.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        det_frame.columnconfigure((0,1,2,3,4,5), weight=1)

        self._detail_vars = {}
        for col, (label, key) in enumerate([
            ("Dataset", "dataset"), ("Architecture", "arch"),
            ("Classes", "n_cls"), ("Inference Time", "latency"),
            ("Top-2 Class", "top2"), ("Top-2 Conf.", "top2c"),
        ]):
            tk.Label(det_frame, text=label, font=FONT_SMALL,
                     bg=CARD, fg=SUBTEXT).grid(row=0, column=col,
                                                padx=8, pady=(8, 1), sticky="w")
            var = tk.StringVar(value="—")
            self._detail_vars[key] = var
            tk.Label(det_frame, textvariable=var, font=("Segoe UI", 10, "bold"),
                     bg=CARD, fg=TEXT).grid(row=1, column=col,
                                             padx=8, pady=(1, 10), sticky="w")

    def _build_footer(self):
        footer = tk.Frame(self, bg=PANEL, pady=5)
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)

        self._status_var = tk.StringVar(value="")
        self._status_lbl = tk.Label(footer, textvariable=self._status_var,
                                     font=FONT_SMALL, bg=PANEL, fg=SUBTEXT,
                                     anchor="w")
        self._status_lbl.grid(row=0, column=0, sticky="w", padx=14)

        tk.Label(footer, text="COM748 · Krishna Kumar Patel · Ulster University",
                 font=FONT_SMALL, bg=PANEL, fg=SUBTEXT,
                 anchor="e").grid(row=0, column=1, sticky="e", padx=14)

    # ── Widget helpers ────────────────────────────────────────────────────────

    def _section(self, parent, text, row):
        f = tk.Frame(parent, bg=PANEL)
        f.grid(row=row, column=0, sticky="ew", padx=0, pady=0)
        tk.Frame(f, bg=ACCENT, width=3, height=22).pack(side="left", padx=(12, 6))
        tk.Label(f, text=text, font=("Segoe UI", 10, "bold"),
                 bg=PANEL, fg=ACCENT).pack(side="left", pady=6)

    def _btn(self, parent, text, cmd, icon="", bg=CARD, font_size=10):
        def on_enter(e): btn.config(bg=_lighten(bg))
        def on_leave(e): btn.config(bg=bg)
        btn = tk.Button(parent, text=f"{icon}  {text}".strip(),
                        command=cmd, bg=bg, fg=WHITE,
                        font=("Segoe UI", font_size, "bold"),
                        relief="flat", cursor="hand2",
                        activebackground=_lighten(bg), activeforeground=WHITE,
                        padx=10, pady=7, bd=0)
        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        return btn

    def _bind_trace(self):
        self._ds_var.trace_add("write", lambda *_: None)
        self._arch_var.trace_add("write", lambda *_: None)

    # ── Style helpers ─────────────────────────────────────────────────────────

    def _draw_placeholder(self):
        c = self._img_canvas
        c.delete("all")
        c.create_rectangle(0, 0, 276, 222, fill="#13161f", outline="")
        c.create_text(138, 95, text="📷", font=("Segoe UI Emoji", 40), fill=SUBTEXT)
        c.create_text(138, 148, text="No image loaded",
                      font=FONT_SMALL, fill=SUBTEXT)
        c.create_text(138, 168, text="Click 'Browse Image…' to open",
                      font=("Segoe UI", 8), fill="#5a6070")

    def _draw_empty_chart(self):
        ax = self._ax
        ax.clear()
        ax.set_facecolor(PANEL)
        self._fig.set_facecolor(PANEL)
        ax.text(0.5, 0.5, "Confidence scores will appear here\nafter running a prediction.",
                transform=ax.transAxes,
                ha="center", va="center",
                fontsize=11, color=SUBTEXT, style="italic",
                fontfamily="Segoe UI")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if hasattr(self, "_canvas"):
            self._canvas.draw()

    def _update_chart(self, ds, classes, probs):
        ax = self._ax
        ax.clear()
        ax.set_facecolor(PANEL)
        self._fig.set_facecolor(PANEL)

        colors_list = BAR_COLORS.get(ds, [ACCENT] * len(classes))
        n = len(classes)
        y_pos = range(n)

        bars = ax.barh(list(y_pos), probs,
                       color=colors_list[:n], height=0.55,
                       edgecolor="none", zorder=3)

        # Value labels on bars
        for bar, prob in zip(bars, probs):
            x = bar.get_width()
            ax.text(min(x + 0.01, 0.99), bar.get_y() + bar.get_height() / 2,
                    f"{prob*100:.1f}%", va="center", ha="left",
                    fontsize=9, color=WHITE, fontfamily="Segoe UI",
                    fontweight="bold" if prob == max(probs) else "normal")

        display_classes = [CLASS_META.get(c, (c, SUBTEXT))[0] for c in classes]
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(display_classes, fontsize=9, color=TEXT,
                           fontfamily="Segoe UI")
        ax.set_xlim(0, 1.15)
        ax.set_xlabel("Confidence", fontsize=9, color=SUBTEXT, fontfamily="Segoe UI")
        ax.set_title("Class Confidence Scores", fontsize=10,
                     color=TEXT, fontfamily="Segoe UI", fontweight="bold", pad=8)
        ax.tick_params(colors=SUBTEXT, labelsize=9)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
        ax.set_facecolor(PANEL)
        ax.grid(axis="x", color="#3a4060", linewidth=0.5, zorder=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        self._canvas.draw()

    # ── Status ────────────────────────────────────────────────────────────────

    def _update_status(self, msg, color=TEXT):
        self._status_var.set(msg)
        self._status_lbl.config(fg=color)

    # ── Dataset/arch name mapping ─────────────────────────────────────────────

    def _current_ds(self):
        label = self._ds_var.get()
        for k, v in DATASET_LABELS.items():
            if v == label or k == label:
                return k
        return "breast"

    def _current_arch(self):
        label = self._arch_var.get()
        for k, v in ARCH_LABELS.items():
            if v == label or k == label:
                return k
        return "resnet50"

    def _on_ds_change(self, event=None):
        self._model = None
        self._ckpt_label.config(text="Model unloaded — please reload.", fg=WARN)
        self._reset_results()

    def _on_arch_change(self, event=None):
        self._model = None
        self._ckpt_label.config(text="Model unloaded — please reload.", fg=WARN)
        self._reset_results()

    def _reset_results(self):
        self._class_label.config(text="—", fg=WHITE)
        self._class_desc.config(text="Run a prediction to see results.")
        self._pred_icon.config(text="?", fg=SUBTEXT)
        self._conf_badge.config(text=" — ", fg=SUBTEXT)
        for var in self._detail_vars.values():
            var.set("—")
        self._draw_empty_chart()

    # ── Load model ────────────────────────────────────────────────────────────

    def _load_model(self):
        if self._loading:
            return
        ds   = self._current_ds()
        arch = self._current_arch()
        ckpt = os.path.join(CHECKPOINT_DIR, f"{ds}_{arch}_best.pth")

        if not os.path.exists(ckpt):
            messagebox.showerror("Checkpoint Not Found",
                                 f"Could not find:\n{ckpt}\n\n"
                                 "Please train the model first.")
            return

        self._loading = True
        self._btn_load.config(state="disabled")
        self._ckpt_label.config(text="Loading model…", fg=ACCENT)
        self._update_status(f"Loading {arch.upper()} for {ds.upper()}…", ACCENT)
        self._progress.start(12)

        threading.Thread(target=self._load_model_thread,
                         args=(ds, arch, ckpt), daemon=True).start()

    def _load_model_thread(self, ds, arch, ckpt):
        try:
            n_cls = len(DATASET_CLASSES[ds])
            model = build_model(arch, n_cls)
            model.load_state_dict(torch.load(ckpt, map_location=self._device))
            model.eval()
            self._model    = model
            self._model_ds = ds
            self.after(0, self._on_model_loaded, ds, arch, ckpt)
        except Exception as ex:
            self.after(0, self._on_model_error, str(ex))

    def _on_model_loaded(self, ds, arch, ckpt):
        self._loading = False
        self._progress.stop()
        self._btn_load.config(state="normal")
        short = os.path.basename(ckpt)
        self._ckpt_label.config(text=f"✓  {short}", fg=SUCCESS)
        self._update_status(
            f"Model loaded: {ARCH_LABELS[arch]}  |  Dataset: {DATASET_LABELS[ds]}  |  "
            f"Classes: {len(DATASET_CLASSES[ds])}  |  Device: {self._device}",
            SUCCESS
        )

    def _on_model_error(self, msg):
        self._loading = False
        self._progress.stop()
        self._btn_load.config(state="normal")
        self._ckpt_label.config(text="Error loading model.", fg=DANGER)
        self._update_status(f"Error: {msg}", DANGER)
        messagebox.showerror("Load Error", msg)

    # ── Browse image ──────────────────────────────────────────────────────────

    def _browse_image(self):
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff *.tif *.webp"),
                ("All files",   "*.*"),
            ]
        )
        if not path:
            return
        try:
            pil = Image.open(path).convert("RGB")
            self._pil_image  = pil
            self._image_path = path
            self._show_preview(pil)
            short = os.path.basename(path)
            self._img_path_label.config(text=short, fg=TEXT)
            self._update_status(f"Image loaded: {short}  ({pil.width}×{pil.height}px)", TEXT)
            self._reset_results()
        except Exception as ex:
            messagebox.showerror("Image Error", str(ex))

    def _show_preview(self, pil_img):
        c = self._img_canvas
        c.delete("all")
        thumb = pil_img.copy()
        thumb.thumbnail((274, 220), Image.LANCZOS)
        # Pad to fill canvas
        pw, ph = thumb.size
        bg_img = Image.new("RGB", (274, 220), color=(19, 22, 31))
        bg_img.paste(thumb, ((274 - pw) // 2, (220 - ph) // 2))
        self._tk_img = ImageTk.PhotoImage(bg_img)
        c.create_image(0, 0, anchor="nw", image=self._tk_img)

    # ── Run prediction ────────────────────────────────────────────────────────

    def _run_predict(self):
        if self._loading:
            return
        if self._model is None:
            messagebox.showwarning("No Model", "Please load a model first.")
            return
        if self._pil_image is None:
            messagebox.showwarning("No Image", "Please select an image first.")
            return

        ds = self._current_ds()
        if hasattr(self, "_model_ds") and self._model_ds != ds:
            messagebox.showwarning(
                "Dataset Mismatch",
                f"Loaded model is for '{self._model_ds}' but selected dataset is '{ds}'.\n"
                "Please reload the model after changing the dataset."
            )
            return

        self._loading = True
        self._btn_predict.config(state="disabled")
        self._update_status("Running inference…", ACCENT)
        self._progress.start(12)

        threading.Thread(target=self._predict_thread,
                         args=(ds,), daemon=True).start()

    def _predict_thread(self, ds):
        try:
            # Preprocessing pipeline identical to evaluation
            prep_fn   = PREPROCESS_FNS.get(ds)
            transform = get_val_test_transform()
            img = self._pil_image.copy()
            if prep_fn:
                try:    img = prep_fn(img)
                except: pass
            tensor = transform(img).unsqueeze(0).to(self._device)

            t0 = time.perf_counter()
            with torch.no_grad():
                logits = self._model(tensor)
                probs  = F.softmax(logits, dim=1).squeeze().cpu().numpy()
            latency_ms = (time.perf_counter() - t0) * 1000

            classes   = DATASET_CLASSES[ds]
            pred_idx  = int(np.argmax(probs))
            pred_cls  = classes[pred_idx]
            pred_conf = float(probs[pred_idx])

            self.after(0, self._on_predict_done,
                       ds, classes, probs, pred_cls, pred_conf, latency_ms)
        except Exception as ex:
            self.after(0, self._on_predict_error, str(ex))

    def _on_predict_done(self, ds, classes, probs, pred_cls, pred_conf, latency_ms):
        self._loading = False
        self._progress.stop()
        self._btn_predict.config(state="normal")

        meta_name, meta_color = CLASS_META.get(pred_cls, (pred_cls, ACCENT))

        # Update result card
        icon = "✅" if "benign" in pred_cls or "_n" in pred_cls else "⚠️"
        self._pred_icon.config(text=icon)
        self._class_label.config(text=pred_cls.replace("_", " ").title(),
                                  fg=meta_color)
        self._class_desc.config(text=meta_name)
        conf_pct = f"{pred_conf * 100:.1f}%"
        self._conf_badge.config(text=f" {conf_pct} ",
                                 bg=meta_color, fg=WHITE,
                                 font=("Segoe UI", 18, "bold"))

        # Top-2
        sorted_idx = np.argsort(probs)[::-1]
        top2_cls   = classes[sorted_idx[1]] if len(classes) > 1 else "—"
        top2_conf  = probs[sorted_idx[1]]   if len(classes) > 1 else 0.0

        arch = self._current_arch()
        self._detail_vars["dataset"].set(DATASET_LABELS[ds].split(" ")[0])
        self._detail_vars["arch"].set(ARCH_LABELS.get(arch, arch))
        self._detail_vars["n_cls"].set(str(len(classes)))
        self._detail_vars["latency"].set(f"{latency_ms:.1f} ms")
        self._detail_vars["top2"].set(top2_cls.replace("_", " ").title())
        self._detail_vars["top2c"].set(f"{top2_conf*100:.1f}%")

        # Update chart
        self._update_chart(ds, classes, probs.tolist())

        self._update_status(
            f"Prediction: {meta_name}  |  Confidence: {conf_pct}  |  "
            f"Inference time: {latency_ms:.1f} ms  |  Device: {self._device}",
            SUCCESS
        )

    def _on_predict_error(self, msg):
        self._loading = False
        self._progress.stop()
        self._btn_predict.config(state="normal")
        self._update_status(f"Inference error: {msg}", DANGER)
        messagebox.showerror("Inference Error", msg)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _lighten(hex_color, amount=30):
    """Lighten a hex colour by adding `amount` to each RGB channel."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i+2], 16) for i in (0, 2, 4))
    r = min(255, r + amount); g = min(255, g + amount); b = min(255, b + amount)
    return f"#{r:02x}{g:02x}{b:02x}"


def _style_ttk():
    """Apply dark theme to ttk widgets."""
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("TCombobox",
                    fieldbackground=CARD,
                    background=CARD,
                    foreground=TEXT,
                    selectbackground=ACCENT,
                    selectforeground=WHITE,
                    insertcolor=TEXT,
                    bordercolor=ACCENT,
                    lightcolor=CARD,
                    darkcolor=CARD,
                    arrowcolor=SUBTEXT,
                    padding=6)
    style.map("TCombobox",
              fieldbackground=[("readonly", CARD)],
              foreground=[("readonly", TEXT)],
              selectbackground=[("readonly", ACCENT)])
    style.configure("TProgressbar",
                    troughcolor=CARD,
                    background=ACCENT,
                    bordercolor=PANEL,
                    lightcolor=ACCENT,
                    darkcolor=ACCENT)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = InferenceApp()
    _style_ttk()

    # Set initial dropdown display values
    app._ds_cb.set(DATASET_LABELS["breast"])
    arch_keys = list(ARCH_LABELS.keys())
    app._arch_var.set(ARCH_LABELS["resnet50"])

    # Centre window on screen
    app.update_idletasks()
    w, h = 1100, 720
    x = (app.winfo_screenwidth()  - w) // 2
    y = (app.winfo_screenheight() - h) // 2
    app.geometry(f"{w}x{h}+{x}+{y}")

    app.mainloop()
