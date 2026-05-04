#!/usr/bin/env bash
# AI-Generated Image Detector - Full Pipeline
# MSML640 Final Project | Vishwaksena Dingari | Spring 2026
#
# Steps 1–8: verify data, visualize, train 4 configs, evaluate, compare,
#             robustness test, execute analysis notebook (saves all plots + report).
#
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh
#
# After pipeline completes, outputs/ contains all plots, metrics, and analysis_report.txt.
# Optional:
#   jupyter notebook     ->  open notebooks/analysis.ipynb  ->  browse/re-run interactively
#   python app_gradio.py  ->  interactive demo UI (http://127.0.0.1:7861)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -d ".venv" ]; then
    source .venv/bin/activate
else
    echo "ERROR: virtual environment not found (.venv)" >&2
    exit 1
fi

mkdir -p outputs
# LOG_FILE="outputs/run_all.log"
# exec > >(tee -a "$LOG_FILE") 2>&1
echo "Started: $(date)"

# -------------------------------------------------------
# Step 1: Verify synthesized training set exists (must be prepared manually before running pipeline)
# Pre-flight steps (run these manually before ./run_all.sh):
#   python src/synthesize.py --n_gan 75 --n_diff 75
#   python scripts/deduplicate.py --synth --delete
#   open dataset/synthesized/   <-- manually review and delete bad images
#   python scripts/prepare_splits.py  (only if splits need to be rebuilt)
#   python src/synthesize.py --rebuild-csv   # rebuild CSV from cleaned images
echo "[1/8] Checking synthesized training set"
if [ -f "splits/synthesized.csv" ]; then
    # echo "  synthesized.csv already exists — delete it to re-download"
    echo "  synthesized.csv found — skipping download"
else
    echo "ERROR: splits/synthesized.csv not found." >&2
    echo "  Complete these pre-flight steps before running the pipeline:" >&2
    echo "    1. python src/synthesize.py --n_gan 75 --n_diff 75" >&2
    echo "    2. python scripts/deduplicate.py --synth --delete" >&2
    echo "    3. open dataset/synthesized/   # manually review and delete bad images" >&2
    echo "    4. python src/synthesize.py --rebuild-csv" >&2
    echo "  Then re-run ./run_all.sh" >&2
    exit 1
fi

# -------------------------------------------------------
# Step 1b: Dataset visualizations (sample grid, augmentation examples, class distribution)
echo ""
echo "[1b/8] Generating dataset visualizations"
python -u src/visualize.py

# -------------------------------------------------------
# Step 2: Config 1 — Baseline (no augmentation, no synthesized data)
echo ""
echo ""
echo "[2/8] Training Config 1: Baseline"
if [ -f "outputs/config_1_baseline/checkpoints/best.pt" ]; then
    # echo "  Already trained — delete outputs/config_1_baseline to retrain"
    echo "  Already trained — delete outputs/config_1_baseline to retrain"
else
    python -u src/train.py --config configs/config_1_baseline.yaml
fi

# -------------------------------------------------------
# Step 3: Config 2 — Augmentation only (flip, crop, color jitter, rotation, blur)
echo ""
echo ""
echo "[3/8] Training Config 2: + Augmentation"
if [ -f "outputs/config_2_augmented/checkpoints/best.pt" ]; then
    # echo "  Already trained"
    echo "  Already trained — delete outputs/config_2_augmented to retrain"
else
    python -u src/train.py --config configs/config_2_augmented.yaml
fi

# -------------------------------------------------------
# Step 4: Config 3 — Synthesized data only (extra fake images added to training)
echo ""
echo ""
echo "[4/8] Training Config 3: + Synthesized Data"
if [ -f "outputs/config_3_synthesized/checkpoints/best.pt" ]; then
    # echo "  Already trained"
    echo "  Already trained — delete outputs/config_3_synthesized to retrain"
else
    python -u src/train.py --config configs/config_3_synthesized.yaml
fi

# -------------------------------------------------------
# Step 5: Config 4 — Both augmentation and synthesized data
echo ""
echo ""
echo "[5/8] Training Config 4: + Augmented + Synthesized"
if [ -f "outputs/config_4_both/checkpoints/best.pt" ]; then
    # echo "  Already trained"
    echo "  Already trained — delete outputs/config_4_both to retrain"
else
    python -u src/train.py --config configs/config_4_both.yaml
fi

# -------------------------------------------------------
# Step 6: Evaluate all 4 configs on the held-out test set
echo ""
echo ""
echo "[6/8] Evaluating all 4 configs on test set"
python -u src/evaluate.py --config configs/config_1_baseline.yaml
python -u src/evaluate.py --config configs/config_2_augmented.yaml
python -u src/evaluate.py --config configs/config_3_synthesized.yaml
python -u src/evaluate.py --config configs/config_4_both.yaml

# -------------------------------------------------------
# Step 7: Side-by-side comparison (Config 1 vs Config 4) and robustness evaluation
echo ""
echo ""
echo "[7/8] Comparison and robustness evaluation"
python -u src/evaluate.py \
    --config configs/config_1_baseline.yaml \
    --compare configs/config_4_both.yaml

# Robustness evaluated on all 4 configs so we can see augmentation effect across the board
python -u src/evaluate.py --config configs/config_1_baseline.yaml --robustness
python -u src/evaluate.py --config configs/config_2_augmented.yaml --robustness
python -u src/evaluate.py --config configs/config_3_synthesized.yaml --robustness
python -u src/evaluate.py --config configs/config_4_both.yaml --robustness

# -------------------------------------------------------
# Step 8: Execute analysis notebook → save outputs inline, export HTML + PDF
echo ""
echo ""
echo "[8/8] Running analysis notebook (execute + HTML + PDF)"

# 8a: Execute notebook in-place (bakes all cell outputs into the .ipynb file)
jupyter nbconvert \
    --to notebook \
    --execute \
    --inplace \
    --ExecutePreprocessor.timeout=300 \
    notebooks/analysis.ipynb \
    && echo "  [8a] analysis.ipynb executed — cell outputs saved inline" \
    || { echo "  WARNING: notebook execution failed — open and run notebooks/analysis.ipynb manually"; }

# 8b: Export to self-contained HTML (always works, no LaTeX needed)
jupyter nbconvert \
    --to html \
    --no-input \
    notebooks/analysis.ipynb \
    --output-dir outputs/ \
    --output analysis_report \
    && echo "  [8b] outputs/analysis_report.html generated" \
    || echo "  WARNING: HTML export failed"

# 8c: Export to PDF via LaTeX (requires texlive; skipped cleanly if not installed)
if command -v xelatex &>/dev/null || command -v pdflatex &>/dev/null; then
    jupyter nbconvert \
        --to pdf \
        notebooks/analysis.ipynb \
        --output-dir outputs/ \
        --output analysis_report \
        && echo "  [8c] outputs/analysis_report.pdf generated" \
        || echo "  WARNING: PDF export failed (LaTeX error — check outputs/analysis_report.tex)"
else
    echo "  [8c] PDF skipped — LaTeX not found (xelatex/pdflatex). Install texlive to enable."
    echo "       HTML report at outputs/analysis_report.html can be printed to PDF from any browser."
fi

echo ""

# -------------------------------------------------------
# Step 8d: Refresh figures/ with latest outputs (keeps REPORT.md plots current on GitHub)
echo "[8d] Refreshing figures/ from outputs/"
mkdir -p figures
cp outputs/dataset_samples.png figures/ 2>/dev/null || true
cp outputs/augmentation_examples.png figures/ 2>/dev/null || true
cp outputs/dataset_stats.png figures/ 2>/dev/null || true
cp outputs/comparative_training_curves.png figures/ 2>/dev/null || true
cp outputs/training_loss_curves.png figures/ 2>/dev/null || true
cp outputs/training_accuracy_curves.png figures/ 2>/dev/null || true
cp outputs/all_confusion_matrices.png figures/ 2>/dev/null || true
cp outputs/baseline_vs_best_confusion.png figures/ 2>/dev/null || true
cp outputs/confusion_matrix_config1.png figures/ 2>/dev/null || true
cp outputs/confusion_matrix_config2.png figures/ 2>/dev/null || true
cp outputs/confusion_matrix_config3.png figures/ 2>/dev/null || true
cp outputs/confusion_matrix_config4.png figures/ 2>/dev/null || true
cp outputs/error_analysis.png figures/ 2>/dev/null || true
cp outputs/robustness_analysis.png figures/ 2>/dev/null || true
cp outputs/roc_curves.png figures/ 2>/dev/null || true
cp outputs/precision_recall_curves.png figures/ 2>/dev/null || true
cp outputs/sensitivity_specificity.png figures/ 2>/dev/null || true
echo "  figures/ updated"

echo ""
echo "Done: $(date)"

# Interactive options (run separately after pipeline):
#   jupyter notebook        ->  open notebooks/analysis.ipynb  ->  browse results
#   python app_gradio.py    ->  interactive demo UI (http://127.0.0.1:7861)
