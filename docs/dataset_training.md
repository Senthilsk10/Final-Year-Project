# Dataset, Loading, and Training

## 1. Dataset Design

The training data is organized as frame triplets:

- `I0`: earlier frame
- `I1`: later frame
- `It`: middle ground-truth frame

For efficient loading, triplets are stored as NumPy arrays:

- `X_train.npy` with shape `(N, 256, 256, 6)`  
  (first 3 channels = `I0`, next 3 channels = `I1`)
- `Y_train.npy` with shape `(N, 256, 256, 3)`  
  (`It`)

### Suggested Construction Workflow

1. Collect temporally ordered satellite frames from a consistent sensor/channel.
2. Form triplets `(I0, It, I1)` where `It` is the real intermediate timestamp.
3. Resize/crop to 256x256 and stack as training arrays.
4. Save arrays as `X_train.npy` and `Y_train.npy`.

## 2. Data Loading Pipeline

The `SatelliteDataset` logic splits `X` into `I0/I1`, loads `Y` as `It`, and converts HWC arrays to CHW tensors.  
Midpoint interpolation is supervised with scalar `t = 0.5`.

### Augmentation

Simple augmentations are used to improve robustness:

- random horizontal flip,
- random vertical flip,
- random temporal swap (`I0` and `I1`).

## 3. Training Configuration

- Epochs: `100`
- Batch size: `2`
- Optimizer: `AdamW(lr=1e-4, weight_decay=1e-4)`
- Scheduler: `CosineAnnealingLR(T_max=300, eta_min=1e-5)`
- Gradient clipping: `max_norm=1.0`

## 4. Loss Formulation

Training combines:

1. **Reconstruction loss** (`L1`) between predicted frame and `It`,
2. **Geometric consistency term** from model internals.

Final objective:

`loss = loss_rec + 0.01 * loss_geo`

## 5. Checkpointing

Average epoch loss is tracked, and the best model is saved as:

`ifrnet_s_best.pth`

## 6. Practical Notes for Thesis Runs

- Keep frame resolution and preprocessing identical between train and export.
- Ensure normalized image values are consistent (`[0,1]` expected by the export/inference path).
- Preserve chronological ordering in triplets to avoid temporal label noise.
