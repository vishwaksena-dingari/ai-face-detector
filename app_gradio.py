"""
app_gradio.py - Gradio demo for MSML640 Face Authenticity Classifier.

Single-page, no tabs. Three-column layout:
  Left   - model selector, val-acc/epoch tiles, config details, robustness, legend
  Center - image display that ALSO accepts drag-and-drop / paste uploads
  Right  - Real / GAN / Diffusion example galleries (4 each)

Clicking a gallery thumbnail OR dropping an image on the center panel
both trigger inference. Gallery clicks show a correct/wrong verdict;
uploaded images show only the probability distribution.

Run from project root:
    source .venv/bin/activate
    python app_gradio.py          # -> http://127.0.0.1:7861
"""

import csv
import json
import random
import sys
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from src.augment import build_eval_transform
from src.model import load_checkpoint

# ─────────────────────────────── constants ───────────────────────────────────

CONFIGS = {
    "Config 1 - Baseline":         "configs/config_1_baseline.yaml",
    "Config 2 - Augmentation":     "configs/config_2_augmented.yaml",
    "Config 3 - Synthesized Data": "configs/config_3_synthesized.yaml",
    "Config 4 - Both (Best ★)":    "configs/config_4_both.yaml",
}
CONFIG_KEYS = list(CONFIGS.keys())
DEFAULT_CFG  = CONFIG_KEYS[3]

CLASS_NAMES  = ["Real Photograph", "GAN-Generated", "Diffusion-Generated"]
CLASS_SHORT  = ["Real", "GAN", "Diffusion"]
CLASS_COLORS = ["#2ECC71", "#E74C3C", "#9B59B6"]
CLASS_SOURCES = ["FFHQ", "TPDNE StyleGAN2", "SFHQ images"]
N_EXAMPLES   = 4

DEVICE = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)

# robustness.json key -> display label
ROB_KEYS = {
    "clean":            "Clean",
    "jpeg_compression": "JPEG",
    "gaussian_noise":   "Noise",
    "gaussian_blur":    "Blur",
    "brightness_shift": "Bright",
}

# ─────────────────────────────── model cache ─────────────────────────────────

_model_cache: dict = {}


def _load_model(config_name: str):
    if config_name not in _model_cache:
        with open(CONFIGS[config_name]) as f:
            cfg = yaml.safe_load(f)
        ckpt_path = Path(cfg["output_dir"]) / "checkpoints" / "best.pt"
        if ckpt_path.exists():
            model, ckpt = load_checkpoint(str(ckpt_path), device=DEVICE)
            model.eval()
            _model_cache[config_name] = (model, ckpt, cfg)
        else:
            _model_cache[config_name] = (None, None, cfg)
    return _model_cache[config_name]


for _k in CONFIG_KEYS:
    print(f"Loading {_k} …", flush=True)
    _load_model(_k)
print(f"All models ready on {DEVICE}.", flush=True)


# ─────────────────────────── example images ──────────────────────────────────

def _load_examples(n: int = N_EXAMPLES, seed: int = 7) -> dict[int, list[str]]:
    p = Path("splits/test.csv")
    if not p.exists():
        return {0: [], 1: [], 2: []}
    buckets: dict[int, list[str]] = {0: [], 1: [], 2: []}
    with open(p) as f:
        for row in csv.DictReader(f):
            lbl = int(row["label"])
            if Path(row["path"]).exists():
                buckets[lbl].append(row["path"])
    rng = random.Random(seed)
    out: dict[int, list[str]] = {}
    for lbl, paths in buckets.items():
        rng.shuffle(paths)
        out[lbl] = paths[:n]
    return out


EXAMPLES: dict[int, list[str]] = _load_examples()


# ─────────────────────────────── inference ───────────────────────────────────

@lru_cache(maxsize=512)
def _infer_path(path: str, config_name: str) -> tuple:
    model, _, _ = _load_model(config_name)
    if model is None:
        return (1 / 3, 1 / 3, 1 / 3)
    pil = Image.open(path).convert("RGB")
    t = build_eval_transform(224)(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(t)
    return tuple(torch.softmax(logits, dim=1)[0].cpu().tolist())


def _infer_pil(image, config_name: str) -> tuple:
    model, _, _ = _load_model(config_name)
    if model is None:
        return (1 / 3, 1 / 3, 1 / 3)
    pil = (
        Image.fromarray(image).convert("RGB")
        if isinstance(image, np.ndarray)
        else image.convert("RGB")
    )
    t = build_eval_transform(224)(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(t)
    return tuple(torch.softmax(logits, dim=1)[0].cpu().tolist())


# ─────────────────────────────── HTML builders ───────────────────────────────

_EMPTY_PRED = (
    "<div style='color:#565680;padding:24px 0;text-align:center;font-size:.85rem;'>"
    "Select a thumbnail or drop an image above</div>"
)


def _prediction_html(probs: tuple, true_label: int | None = None) -> str:
    pred  = int(np.argmax(probs))
    color = CLASS_COLORS[pred]
    conf  = float(probs[pred]) * 100

    verdict = ""
    if true_label is not None:
        ok   = pred == true_label
        vc   = "#2ECC71" if ok else "#E74C3C"
        icon = "Correct" if ok else f"Wrong - truth: {CLASS_SHORT[true_label]}, predicted: {CLASS_SHORT[pred]}"
        verdict = (
            f'<div style="background:{vc}1a;border-left:3px solid {vc};border-radius:4px;'
            f'padding:7px 12px;font-size:.85rem;font-weight:600;color:{vc};margin-bottom:10px;">'
            f'{icon}</div>'
        )

    pred_box = (
        f'<div style="margin-bottom:10px;">'
        f'<div style="font-size:.62rem;text-transform:uppercase;letter-spacing:.1em;'
        f'color:#7070a0;margin-bottom:3px;">Prediction</div>'
        f'<div style="font-size:1.25rem;font-weight:700;color:{color};">{CLASS_NAMES[pred]}</div>'
        f'<div style="font-size:.82rem;color:#9090b0;margin-top:1px;">{conf:.1f}% confidence</div>'
        f'</div>'
    )

    bars = '<div>'
    for i, (short, p) in enumerate(zip(CLASS_SHORT, probs)):
        pct  = float(p) * 100
        clr  = CLASS_COLORS[i]
        bold = "font-weight:700;" if i == pred else ""
        bars += (
            f'<div style="margin-bottom:8px;">'
            f'<div style="display:flex;justify-content:space-between;margin-bottom:3px;">'
            f'<span style="font-size:.82rem;{bold}color:{clr};">{short}</span>'
            f'<span style="font-size:.82rem;color:#9090b0;">{pct:.1f}%</span></div>'
            f'<div style="background:#131325;border-radius:3px;height:5px;overflow:hidden;">'
            f'<div style="background:{clr};width:{pct:.2f}%;height:5px;border-radius:3px;"></div>'
            f'</div></div>'
        )
    bars += "</div>"

    return verdict + pred_box + bars


def _model_info_html(config_name: str) -> str:
    _, ckpt, cfg = _load_model(config_name)
    if ckpt is None:
        return "<p style='color:#7070a0;font-size:.82rem;margin:4px 0;'>No checkpoint found.</p>"

    val_acc = ckpt.get("val_acc", 0) * 100
    epoch   = ckpt.get("epoch", "?")
    aug     = "Yes" if cfg.get("augmentation") else "No"
    synth   = "Yes" if cfg.get("synthesized")  else "No"
    dropout = cfg.get("dropout", 0.3)

    # Test accuracy tile
    test_str = "-"
    output_dir = Path(cfg.get("output_dir", ""))
    tm_path    = output_dir / "test_metrics.json"
    if tm_path.exists():
        with open(tm_path) as f:
            tm = json.load(f)
        test_str = f"{tm['accuracy'] * 100:.1f}%"

    tiles = (
        f'<div style="display:flex;gap:6px;margin:8px 0 10px;">'
        f'<div style="flex:1;background:#0d0d20;border:1px solid #1a1a2e;'
        f'border-radius:6px;padding:8px 10px;">'
        f'<div style="font-size:.55rem;color:#7070a0;letter-spacing:.08em;'
        f'text-transform:uppercase;margin-bottom:2px;">Val acc</div>'
        f'<div style="font-size:1.1rem;font-weight:700;color:#e2e2e8;">{val_acc:.1f}%</div>'
        f'</div>'
        f'<div style="flex:1;background:#0d0d20;border:1px solid #1a1a2e;'
        f'border-radius:6px;padding:8px 10px;">'
        f'<div style="font-size:.55rem;color:#7070a0;letter-spacing:.08em;'
        f'text-transform:uppercase;margin-bottom:2px;">Test acc</div>'
        f'<div style="font-size:1.1rem;font-weight:700;color:#e2e2e8;">{test_str}</div>'
        f'</div>'
        f'<div style="flex:1;background:#0d0d20;border:1px solid #1a1a2e;'
        f'border-radius:6px;padding:8px 10px;">'
        f'<div style="font-size:.55rem;color:#7070a0;letter-spacing:.08em;'
        f'text-transform:uppercase;margin-bottom:2px;">Epoch</div>'
        f'<div style="font-size:1.1rem;font-weight:700;color:#e2e2e8;">{epoch}</div>'
        f'</div>'
        f'</div>'
    )

    details = (
        f'<div style="font-size:.78rem;line-height:1.8;color:#9090b0;margin-bottom:4px;">'
        f'<span style="color:#b0b0cc;font-weight:700;">Aug:</span> {aug}&nbsp;&nbsp;'
        f'<span style="color:#b0b0cc;font-weight:700;">Synth:</span> {synth}&nbsp;&nbsp;'
        f'<span style="color:#b0b0cc;font-weight:700;">Dropout:</span> {dropout}'
        f'</div>'
        f'<div style="font-size:.76rem;color:#7070a0;margin-bottom:10px;">'
        f'Backbone: ResNet-50 (ImageNet, finetuned)'
        f'</div>'
    )

    # Robustness bars - keys match robustness.json exactly
    rob_html = ""
    rob_path = output_dir / "robustness.json"
    if rob_path.exists():
        with open(rob_path) as f:
            rob = json.load(f)
        rob_html = (
            '<div style="margin-bottom:10px;">'
            '<div style="font-size:.62rem;color:#7070a0;text-transform:uppercase;'
            'letter-spacing:.08em;margin-bottom:6px;">Robustness</div>'
        )
        for key, label in ROB_KEYS.items():
            acc = rob.get(key, 0) * 100
            clr = "#2ECC71" if acc >= 90 else "#F39C12" if acc >= 75 else "#E74C3C"
            rob_html += (
                f'<div style="display:flex;align-items:center;gap:6px;margin-bottom:5px;">'
                f'<span style="font-size:.72rem;color:#9090b0;width:38px;">{label}</span>'
                f'<div style="flex:1;background:#131325;border-radius:3px;height:4px;overflow:hidden;">'
                f'<div style="background:{clr};width:{acc:.1f}%;height:4px;border-radius:3px;"></div>'
                f'</div>'
                f'<span style="font-size:.72rem;color:#9090b0;width:34px;text-align:right;">'
                f'{acc:.0f}%</span>'
                f'</div>'
            )
        rob_html += '</div>'

    # Legend + data sources
    legend = (
        '<div style="padding-top:8px;border-top:1px solid #1a1a2e;">'
        '<div style="font-size:.62rem;color:#7070a0;text-transform:uppercase;'
        'letter-spacing:.08em;margin-bottom:7px;">Classes</div>'
    )
    for i in range(3):
        legend += (
            f'<div style="display:flex;align-items:baseline;gap:6px;margin-bottom:5px;">'
            f'<span style="color:{CLASS_COLORS[i]};font-size:.9rem;line-height:1;">&#9632;</span>'
            f'<span style="font-size:.78rem;color:#e2e2e8;">{CLASS_NAMES[i]}</span>'
            f'<span style="font-size:.70rem;color:#565680;">({CLASS_SOURCES[i]})</span>'
            f'</div>'
        )
    legend += '</div>'

    return tiles + details + rob_html + legend


def _section_header(label: str, color: str, count: int) -> str:
    return (
        f'<div style="display:flex;align-items:center;gap:8px;'
        f'padding:5px 8px;margin:0 0 0 0;'
        f'border-left:3px solid {color};background:{color}18;border-radius:0 4px 0 0;">'
        f'<span style="color:{color};font-size:.83rem;font-weight:700;">{label}</span>'
        f'<span style="color:#565680;font-size:.73rem;">({count} examples)</span>'
        f'</div>'
    )


# ─────────────────────────────── initial state ───────────────────────────────

def _initial_state():
    paths = EXAMPLES.get(0, [])
    if not paths:
        return None, _EMPTY_PRED
    path  = paths[0]
    probs = _infer_path(path, DEFAULT_CFG)
    img   = Image.open(path).convert("RGB")
    return img, _prediction_html(probs, true_label=0)


# ─────────────────────────────── CSS ─────────────────────────────────────────

_CSS = """
html, body {
    height: 100vh !important;
    max-height: 100vh !important;
    overflow: hidden !important;
    background: #080814 !important;
}
#root,
.gradio-container,
.gradio-container > .main,
.gradio-container > .main > .wrap {
    background: #080814 !important;
    width: 100% !important;
    height: 100vh !important;
    max-height: 100vh !important;
    min-height: unset !important;
    overflow: hidden !important;
    padding: 10px 18px 6px !important;
}
footer { display: none !important; }

/* Kill all scrollbars everywhere */
* { scrollbar-width: none !important; }
*::-webkit-scrollbar { display: none !important; width: 0 !important; height: 0 !important; }

.gallery-container,
.gallery-container > div,
.svelte-1kyws56,
.grid-wrap { overflow: hidden !important; }

.thumbnail-item img { object-fit: cover !important; border-radius: 4px; }
label span { color: #7070a0 !important; font-size: 0.78rem !important; }

/* Image upload drop zone - violet border, subtle background */
.gradio-image,
.gradio-image > .wrap,
.image-container {
    border: 1px solid #3d2b6e !important;
    border-radius: 8px !important;
    background: #0d0b1a !important;
    overflow: hidden !important;
}

/* Kill top gap on model dropdown */
#model-dd,
#model-dd > *,
#model-dd > div:first-child {
    margin-top: 0 !important;
    padding-top: 0 !important;
}

/* Override Gradio CSS variables so compiled Svelte CSS sees transparent */
:root {
    --block-label-background-fill: transparent !important;
    --block-background-fill: transparent !important;
}

/* Strip all block container backgrounds/borders - every Gradio wrapper layer */
.block,
div.block,
.gradio-container .block,
fieldset.block,
div[class*="block"],
label.block,
.gradio-dropdown,
.gradio-dropdown > div,
.gradio-dropdown > label,
.gradio-dropdown label,
.gradio-dropdown label span,
.gradio-dropdown * > label,
[data-testid="dropdown"],
[data-testid="dropdown"] > label,
[data-testid="dropdown"] label {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

/* Gallery group cards - transparent, just rely on header left-bar for grouping */
.gradio-group,
div.gradio-group {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    overflow: hidden !important;
    padding: 0 !important;
    gap: 4px !important;
}
.gradio-group > .block,
.gradio-group > div {
    padding: 0 !important;
    margin: 0 !important;
}
"""

# ─────────────────────────────── app layout ──────────────────────────────────

def build_app() -> gr.Blocks:
    init_img, init_pred = _initial_state()

    with gr.Blocks(
        title="Face Authenticity Classifier",
        fill_width=True,
        fill_height=True,
    ) as demo:

        # ── page header ──────────────────────────────────────────────────────
        gr.HTML("""
        <div style="padding:6px 0 8px;border-bottom:1px solid #1a1a2e;margin-bottom:10px;">
          <div style="font-size:1.55rem;font-weight:800;color:#e2e2e8;
                      letter-spacing:-.02em;line-height:1.2;">
            Face Authenticity Classifier
          </div>
          <div style="font-size:.78rem;color:#7070a0;margin-top:3px;">
            ResNet-50, 3-class detector:
            <span style="color:#2ECC71;">Real photograph</span>,
            <span style="color:#E74C3C;">GAN-generated</span>,
            <span style="color:#9B59B6;">Diffusion-generated</span>
          </div>
        </div>
        """)

        with gr.Row(equal_height=False):

            # ── LEFT: model selector + info ──────────────────────────────────
            with gr.Column(scale=1, min_width=210):
                # gr.HTML('<p style="color:#7070a0;font-size:0.92rem;margin:0;padding:0;line-height:1;">Model</p>')
                model_dd = gr.Dropdown(
                    choices=CONFIG_KEYS,
                    value=DEFAULT_CFG,
                    label="Model",
                    # show_label=False,
                    interactive=True,
                    elem_id="model-dd",
                )
                model_info = gr.HTML(value=_model_info_html(DEFAULT_CFG))

            # ── CENTER: image display + upload + prediction ───────────────────
            with gr.Column(scale=2):
                center_img = gr.Image(
                    value=init_img,
                    label="Drop or paste an image, or click a thumbnail",
                    interactive=True,
                    sources=["upload", "clipboard"],
                    buttons=[],
                    height=330,
                    show_label=True,
                )
                pred_html = gr.HTML(value=init_pred)

            # ── RIGHT: example galleries ──────────────────────────────────────
            with gr.Column(scale=2, elem_classes=["gallery-col"]):
                galleries = []
                for cls_idx in range(3):
                    paths = EXAMPLES.get(cls_idx, [])
                    imgs  = [Image.open(p).convert("RGB") for p in paths if Path(p).exists()]
                    color = CLASS_COLORS[cls_idx]
                    with gr.Group(elem_classes=[f"gallery-group-{cls_idx}"]):
                        gr.HTML(_section_header(CLASS_NAMES[cls_idx], color, len(imgs)))
                        g = gr.Gallery(
                            value=imgs,
                            columns=N_EXAMPLES,
                            rows=1,
                            height=148,
                            allow_preview=False,
                            interactive=False,
                            show_label=False,
                            object_fit="cover",
                        )
                    galleries.append(g)

        # ── event wiring ─────────────────────────────────────────────────────

        def _make_gallery_handler(cls_idx: int):
            def handler(config_name: str, evt: gr.SelectData):
                paths = EXAMPLES.get(cls_idx, [])
                if not paths or evt.index >= len(paths):
                    return None, _EMPTY_PRED
                path  = paths[evt.index]
                probs = _infer_path(path, config_name)
                img   = Image.open(path).convert("RGB")
                return img, _prediction_html(probs, true_label=cls_idx)
            return handler

        def on_upload(image, config_name: str):
            if image is None:
                return _EMPTY_PRED
            probs = _infer_pil(image, config_name)
            return _prediction_html(probs, true_label=None)

        def on_model_change(config_name: str):
            return _model_info_html(config_name)

        for cls_idx, gallery in enumerate(galleries):
            gallery.select(
                fn=_make_gallery_handler(cls_idx),
                inputs=[model_dd],
                outputs=[center_img, pred_html],
            )

        center_img.upload(
            fn=on_upload,
            inputs=[center_img, model_dd],
            outputs=[pred_html],
        )

        model_dd.change(
            fn=on_model_change,
            inputs=[model_dd],
            outputs=[model_info],
        )

    return demo


# ─────────────────────────────── launch ──────────────────────────────────────

if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7861,
        theme=gr.themes.Base(
            primary_hue=gr.themes.colors.violet,
            secondary_hue=gr.themes.colors.purple,
            neutral_hue=gr.themes.colors.slate,
            font=gr.themes.GoogleFont("Inter"),
        ).set(
            body_background_fill="#080814",
            body_background_fill_dark="#080814",
            background_fill_primary="#0d0d1e",
            background_fill_primary_dark="#0d0d1e",
            background_fill_secondary="#0d0d1e",
            background_fill_secondary_dark="#0d0d1e",
            block_background_fill="#0d0d1e",
            block_background_fill_dark="#0d0d1e",
            block_border_color="#1a1a2e",
            block_border_color_dark="#1a1a2e",
            block_shadow="none",
            block_shadow_dark="none",
            input_background_fill="#0d0d1e",
            input_background_fill_dark="#0d0d1e",
            input_border_color="#1a1a2e",
            input_border_color_dark="#1a1a2e",
            button_primary_background_fill="#6d28d9",
            button_primary_background_fill_dark="#6d28d9",
            button_primary_background_fill_hover="#7c3aed",
            button_primary_text_color="#ffffff",
            body_text_color="#e2e2e8",
            body_text_color_dark="#e2e2e8",
            body_text_color_subdued="#9090b0",
            block_label_background_fill="#080814",
            block_label_background_fill_dark="#080814",
            block_label_text_color="#7070a0",
            block_label_text_color_dark="#7070a0",
            block_title_text_color="#e2e2e8",
            block_title_text_color_dark="#e2e2e8",
        ),
        css=_CSS,
    )
