# ONNX Export and Deployment

## 1. Export Strategy

The compact interpolation model is exported for browser use with these constraints:

- fixed input shape for `I0` and `I1`: `[1, 3, 256, 256]`
- time input `t`: `[1, 1, 1, 1]`
- output: `pred` only (interpolated frame)
- opset: `16`

The final model is stored as a single inline ONNX file:

`ifrnet_s_web_inline.onnx`

## 2. Why a Single-File ONNX

Single-file export simplifies:

- browser upload and local testing,
- model portability in thesis demonstrations,
- reproducibility across systems without external tensor shards.

## 3. Browser Inference Path

### Standalone page (`ifrnet_inference.html`)

1. Load `ifrnet_s_web_inline.onnx`.
2. Upload two frames (`I0`, `I1`).
3. Set interpolation factor `t` (default midpoint).
4. Run inference and save interpolated output.

Runtime backend: **onnxruntime-web (WASM)**.

## 4. Map-Based Demonstration (`production/`)

The production demo links satellite tiles, selected temporal windows, and interpolation output:

- `index.js`: local proxy for WMS tile retrieval
- `main.js`: ONNX loading, preprocessing, interpolation tree, video synthesis
- `index.html`: UI (timestamp selection, area selection, model upload)

Run:

```bash
cd production
npm install
node index.js
```

Then open `production/index.html` and load the ONNX model from the UI.

## 5. Input/Output Contract for Reproducibility

- Inputs are interpreted as RGB and normalized to `[0,1]`.
- Output is converted back to display range (`[0,255]`) for visualization.
- If output is already in display scale, conversion logic auto-detects and preserves values.

## 6. Deployment Notes

- Fixed-size inference keeps runtime predictable for browser execution.
- Local proxy avoids direct browser restrictions during remote tile access.
- The compact ONNX artifact supports fast setup for demonstrations and thesis defense workflows.
