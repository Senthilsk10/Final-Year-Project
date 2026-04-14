# Compact IFRNet-Inspired Satellite Frame Interpolation

This repository presents a compact, thesis-oriented implementation inspired by the IFRNet paper for video frame interpolation on satellite imagery.  
The focus is a **small model footprint**, a **clear research pipeline**, and **practical deployment** through a browser-ready ONNX model.

## Project Goals

1. Build a lightweight IFRNet-style interpolation workflow for satellite sequences.
2. Train with custom triplet data (`I0`, `I1`, `It`) at 256x256 resolution.
3. Export a single-file ONNX model for web inference.
4. Demonstrate interpolation in both single-image and map-based workflows.

## Repository Structure

```text
pytorch-model/
|- README.md
|- Pytorch_ML.ipynb                 # notebook version of training + export workflow
|- pytorch_ml.py                    # script-form pipeline (dataset, training, export notes)
|- ifrnet_s_best.pth                # trained compact model checkpoint
|- ifrnet_s_web_inline.onnx         # single-file ONNX model for browser runtime
|- ifrnet_inference.html            # standalone local inference page
|- production/                      # map + WMS + ONNX interpolation demo
|  |- index.html
|  |- main.js
|  |- index.js                      # local proxy server for WMS image fetch
|  |- style.css
|  \- package.json
\- docs/
   |- thesis_overview.md
   |- dataset_training.md
   \- onnx_deployment.md
```

## Dataset Format and Loading

The training pipeline expects paired `.npy` arrays:

- `X_train.npy`: shape **(N, 256, 256, 6)**  
  (frame `I0` and frame `I1` stacked channel-wise)
- `Y_train.npy`: shape **(N, 256, 256, 3)**  
  (target middle frame `It`)

Data loading applies lightweight augmentation:

- horizontal flip
- vertical flip
- temporal swap (`I0 <-> I1`)

Interpolation target time is fixed to `t = 0.5` (midpoint supervision).

### Dataset Notes

- Training arrays are expected to be prepared externally and placed locally.
- The repository includes sample satellite PNG frames for quick visual checks.
- The `production/` demo fetches timestamped satellite tiles through a local proxy and applies interpolation on selected regions.

## Training Summary

- Optimizer: **AdamW** (`lr=1e-4`, `weight_decay=1e-4`)
- Scheduler: **CosineAnnealingLR** (`T_max=300`, `eta_min=1e-5`)
- Epochs: **100**
- Batch size: **2**
- Loss: reconstruction + geometric consistency term
- Best checkpoint saved as `ifrnet_s_best.pth`

## ONNX Export and Inference

The compact model is exported for browser inference with:

- fixed input size `[1, 3, 256, 256]`
- midpoint control input `t` with shape `[1, 1, 1, 1]`
- output `pred` (interpolated frame)
- opset 16 and inline weights (`ifrnet_s_web_inline.onnx`)

## How to Run

### A) Training / Research Workflow

Install the required Python packages:

```bash
pip install torch torchvision numpy opencv-python onnx onnxscript onnxruntime
```

Use `Pytorch_ML.ipynb` (recommended for thesis experiments) to run:

1. dataset loading
2. training loop
3. checkpoint saving
4. ONNX export and quick verification

### B) Standalone ONNX Inference (single pair)

1. Open `ifrnet_inference.html` in a browser.
2. Upload `ifrnet_s_web_inline.onnx`.
3. Upload two frames (`I0`, `I1`) and run interpolation.

### C) Map-Based Demo (WMS + interpolation)

```bash
cd production
npm install
node index.js
```

Then open `production/index.html` and load the ONNX model from the UI.

## Documentation

Detailed thesis-style documentation is in `docs/`:

- `docs/thesis_overview.md`
- `docs/dataset_training.md`
- `docs/onnx_deployment.md`

## Research Positioning

This work is inspired by the IFRNet paper and adapts the idea into a smaller, practical implementation for satellite interpolation experiments and demonstration workflows.
