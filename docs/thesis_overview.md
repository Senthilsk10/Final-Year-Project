# Thesis Overview

## 1. Problem Statement

Satellite products are often available at fixed temporal intervals. Many analysis tasks (short-term weather interpretation, cloud motion tracking, event visualization) benefit from denser intermediate frames.  
This project addresses that gap with a compact IFRNet-inspired interpolation model designed for practical experimentation.

## 2. Objective

The objective is to build a lightweight end-to-end system that:

1. learns midpoint frame synthesis from satellite image triplets,
2. exports a browser-deployable ONNX model,
3. supports both controlled single-pair inference and map-based visualization.

## 3. Method in Brief

- Input: two RGB frames (`I0`, `I1`) and interpolation time `t`.
- Target: middle frame `It` for supervised training (`t = 0.5`).
- Resolution: 256x256 to keep compute and memory requirements small.
- Deployment: ONNX Runtime Web (WASM execution provider).

## 4. Key Artifacts

- `ifrnet_s_best.pth`: trained compact checkpoint.
- `ifrnet_s_web_inline.onnx`: single-file ONNX model for web use.
- `ifrnet_inference.html`: direct model upload and frame interpolation.
- `production/`: map + satellite tile + interpolation interface.

## 5. Scope

This repository is intentionally minimal and focused on reproducible thesis demonstration:

- compact model workflow,
- clear data specification,
- straightforward training setup,
- portable deployment path.

## 6. Current Limitations

- fixed-size inference at 256x256,
- midpoint-focused supervision in training,
- dataset files are expected externally (not bundled in this repository).
