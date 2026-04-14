// ============================================================
//  main.js  –  IFRNet-S frame interpolation via ONNX Runtime
//  Replaces: TensorFlow.js + parallel sepconv model
//  Requires: onnxruntime-web (loaded in index.html)
//  Model:    ifrnet_s_web_inline.onnx  (user-uploaded, no fetch)
// ============================================================

// ── CONFIGURATION ────────────────────────────────────────────
const TARGET_INTERMEDIATE_FRAMES = 30; // exact in-between frames per adjacent anchor pair
const VIDEO_FPS          = 30;
const FRAME_SIZE         = 256;
const MIDPOINT_T         = 0.5;   // IFRNet model was trained for midpoint prediction

// ── MODULE STATE ─────────────────────────────────────────────
let ortSession = null;             // ort.InferenceSession, null until model loaded

// ── LOGGING HELPERS ──────────────────────────────────────────
function logInfo(msg)  { console.log(`[IFRNet] ℹ️  ${msg}`); }
function logOk(msg)    { console.log(`[IFRNet] ✅  ${msg}`); }
function logWarn(msg)  { console.warn(`[IFRNet] ⚠️  ${msg}`); }
function logErr(msg)   { console.error(`[IFRNet] ❌  ${msg}`); }
function logStep(step, total, msg) {
    console.log(`[IFRNet] [${step}/${total}] ${msg}`);
}

// ── MODEL LOADING (from File object, zero network) ───────────
/**
 * Call this once with the File chosen by the user.
 * The ArrayBuffer is read locally – no network request is made.
 *
 * @param {File} file  – the .onnx file object from <input type="file">
 */
async function loadOnnxModel(file) {
    if (!(file instanceof File)) {
        logErr('loadOnnxModel: argument must be a File object.');
        throw new TypeError('Expected a File object.');
    }

    logInfo(`Reading model file: "${file.name}" (${(file.size / 1e6).toFixed(2)} MB)`);

    // ort WASM paths point to the CDN so the .wasm workers load correctly,
    // but the MODEL ITSELF is read from the local File — no model fetch.
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/';

    const t0 = performance.now();
    const modelBuffer = await file.arrayBuffer();
    logInfo(`File read into ArrayBuffer in ${Math.round(performance.now()-t0)} ms`);

    logInfo('Creating ONNX InferenceSession (wasm backend)…');
    const t1 = performance.now();
    ortSession = await ort.InferenceSession.create(modelBuffer, {
        executionProviders: ['wasm'],
    });
    const loadMs = Math.round(performance.now() - t1);

    logOk(`Session ready in ${loadMs} ms`);
    logOk(`  Input  names : ${ortSession.inputNames.join(', ')}`);
    logOk(`  Output names : ${ortSession.outputNames.join(', ')}`);

    return ortSession;
}

// ── IMAGE → FLOAT32 TENSOR (CHW layout) ──────────────────────
/**
 * Load an image URL and return a Float32Array in CHW [1,3,H,W] layout,
 * normalised to [0, 1].
 *
 * @param {string} url
 * @returns {Promise<Float32Array>}
 */
async function urlToChwFloat32(url) {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.src = url;
    await new Promise((res, rej) => { img.onload = res; img.onerror = rej; });

    const canvas = document.createElement('canvas');
    canvas.width = FRAME_SIZE;
    canvas.height = FRAME_SIZE;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0, FRAME_SIZE, FRAME_SIZE);

    const { data } = ctx.getImageData(0, 0, FRAME_SIZE, FRAME_SIZE); // RGBA uint8
    const HW = FRAME_SIZE * FRAME_SIZE;
    const tensor = new Float32Array(3 * HW);

    for (let i = 0; i < HW; i++) {
        tensor[i]        = data[i * 4]     / 255.0;   // R channel
        tensor[HW + i]   = data[i * 4 + 1] / 255.0;   // G channel
        tensor[2*HW + i] = data[i * 4 + 2] / 255.0;   // B channel
    }
    return tensor;
}

// ── SINGLE INFERENCE CALL ────────────────────────────────────
/**
 * Run IFRNet-S midpoint interpolation for one pair.
 * Returns a clamped [0,255] uint8 ImageData-ready Uint8ClampedArray (RGBA).
 *
 * @param {Float32Array} chwI0   – CHW float32 frame A
 * @param {Float32Array} chwI1   – CHW float32 frame B
 * @returns {Promise<Uint8ClampedArray>}  RGBA pixel array, 256×256
 */
async function runIFRNet(chwI0, chwI1) {
    if (!ortSession) throw new Error('ONNX session not loaded. Call loadOnnxModel() first.');

    const HW = FRAME_SIZE * FRAME_SIZE;
    const feeds = {};
    ortSession.inputNames.forEach(name => {
        if (name === 'I0') feeds[name] = new ort.Tensor('float32', chwI0, [1, 3, FRAME_SIZE, FRAME_SIZE]);
        else if (name === 'I1') feeds[name] = new ort.Tensor('float32', chwI1, [1, 3, FRAME_SIZE, FRAME_SIZE]);
        else if (name === 't')  feeds[name] = new ort.Tensor('float32', new Float32Array([MIDPOINT_T]), [1, 1, 1, 1]);
    });

    const result = await ortSession.run(feeds);
    const outData = result[ortSession.outputNames[0]].data; // Float32Array, CHW

    // Auto-detect output scale: model may output [0,1] or [0,255]
    let maxVal = 0;
    for (let i = 0; i < outData.length; i++) if (outData[i] > maxVal) maxVal = outData[i];
    const scale = maxVal <= 1.5 ? 255.0 : 1.0;

    const rgba = new Uint8ClampedArray(HW * 4);
    for (let i = 0; i < HW; i++) {
        rgba[i * 4]     = Math.min(255, Math.max(0, Math.round(outData[i]         * scale)));
        rgba[i * 4 + 1] = Math.min(255, Math.max(0, Math.round(outData[HW + i]   * scale)));
        rgba[i * 4 + 2] = Math.min(255, Math.max(0, Math.round(outData[2*HW + i] * scale)));
        rgba[i * 4 + 3] = 255;
    }
    return rgba;
}

// ── MIDPOINT INTERPOLATION TREE BETWEEN TWO FRAMES ───────────
/**
 * Recursively generate a target number of midpoint-predicted frames
 * between two CHW Float32Arrays (ordered chronologically).
 *
 * At each node we predict midpoint at t=0.5, then recurse on
 * A→mid and mid→B using already generated mid frames, matching
 * interpolation-tree behavior.
 *
 * @param {Float32Array} chwA
 * @param {Float32Array} chwB
 * @param {number}       frameCount  – number of intermediate frames to generate
 * @param {number}       tA     – global t of frame A (default 0)
 * @param {number}       tB     – global t of frame B (default 1)
 * @param {object}       counter  – {done, total} for logging
 * @returns {Promise<Uint8ClampedArray[]>}
 */
async function interpolationTree(chwA, chwB, frameCount, tA = 0, tB = 1, counter = null) {
    if (frameCount <= 0) return [];

    const tMid = (tA + tB) / 2;
    const t0 = performance.now();

    logInfo(`  tree: t=${tMid.toFixed(4)} (remaining=${frameCount})`);
    const midRgba = await runIFRNet(chwA, chwB); // midpoint-only model; recursion defines global ordering
    const inferMs = Math.round(performance.now() - t0);

    if (counter) {
        counter.done++;
        logStep(counter.done, counter.total, `inference done in ${inferMs} ms  [t≈${tMid.toFixed(3)}]`);
    }

    // Convert midRgba → CHW Float32 so we can recurse
    const chwMid = rgbaToChwFloat32(midRgba);

    const leftCount = Math.floor(frameCount / 2);
    const rightCount = frameCount - leftCount - 1;

    const left = await interpolationTree(chwA, chwMid, leftCount, tA, tMid, counter);
    const right = await interpolationTree(chwMid, chwB, rightCount, tMid, tB, counter);

    return [...left, midRgba, ...right];
}

/** RGBA Uint8ClampedArray  →  CHW Float32Array */
function rgbaToChwFloat32(rgba) {
    const HW = FRAME_SIZE * FRAME_SIZE;
    const chw = new Float32Array(3 * HW);
    for (let i = 0; i < HW; i++) {
        chw[i]        = rgba[i * 4]     / 255.0;
        chw[HW + i]   = rgba[i * 4 + 1] / 255.0;
        chw[2*HW + i] = rgba[i * 4 + 2] / 255.0;
    }
    return chw;
}

/** CHW Float32Array  →  RGBA Uint8ClampedArray (already normalised [0,1]) */
function chwFloat32ToRgba(chw) {
    const HW = FRAME_SIZE * FRAME_SIZE;
    const rgba = new Uint8ClampedArray(HW * 4);
    for (let i = 0; i < HW; i++) {
        rgba[i * 4]     = Math.round(Math.min(1, Math.max(0, chw[i]))        * 255);
        rgba[i * 4 + 1] = Math.round(Math.min(1, Math.max(0, chw[HW + i]))   * 255);
        rgba[i * 4 + 2] = Math.round(Math.min(1, Math.max(0, chw[2*HW + i])) * 255);
        rgba[i * 4 + 3] = 255;
    }
    return rgba;
}

// ── MAIN PIPELINE: URLs → Video Blob URL ─────────────────────
/**
 * Given an ordered list of image URLs (one per WMS timestamp),
 * fetch the images, interpolate adjacent pairs in series (batch),
 * and encode the result as a WebM video blob URL.
 *
 * @param {string[]} urls   – ordered list of WMS tile URLs
 * @returns {Promise<string>}  Object URL for a video/webm blob
 */
async function tensorToVideo(urls) {
    if (!ortSession) {
        logErr('tensorToVideo: ONNX model not loaded. Call loadOnnxModel() first.');
        throw new Error('Model not loaded.');
    }

    const totalPairs = urls.length - 1;
    if (totalPairs < 1) {
        throw new Error('Need at least two ordered timestamps to interpolate.');
    }

    logInfo(`=== tensorToVideo start ===`);
    logInfo(`  Total URL count      : ${urls.length}`);
    logInfo(`  Pairs to interpolate : ${totalPairs}  (full ordered sequence)`);
    logInfo(`  Intermediate frames  : ${TARGET_INTERMEDIATE_FRAMES} / pair (midpoint interpolation tree)`);
    logInfo(`  Video FPS            : ${VIDEO_FPS}`);

    const totalInferences = totalPairs * TARGET_INTERMEDIATE_FRAMES;
    const counter = { done: 0, total: totalInferences };

    // ── Collect all RGBA frames sequentially (batch, not parallel) ──
    const allRgbaFrames = [];
    const tPipelineStart = performance.now();

    for (let pairIdx = 0; pairIdx < totalPairs; pairIdx++) {
        const urlA = urls[pairIdx];
        const urlB = urls[pairIdx + 1];

        logInfo(`── Pair ${pairIdx + 1}/${totalPairs}: loading images…`);
        const tLoadStart = performance.now();

        const [chwA, chwB] = await Promise.all([
            urlToChwFloat32(urlA),
            urlToChwFloat32(urlB),
        ]);
        logOk(`  Images loaded in ${Math.round(performance.now() - tLoadStart)} ms`);

        // Include the anchor frame A at the start of each pair
        allRgbaFrames.push(chwFloat32ToRgba(chwA));
        logInfo(`  Pushed anchor frame A  [pair ${pairIdx+1}]`);

        logInfo(`  Starting interpolation tree (${TARGET_INTERMEDIATE_FRAMES} target intermediates)…`);
        const tTreeStart = performance.now();
        const intermediates = await interpolationTree(chwA, chwB, TARGET_INTERMEDIATE_FRAMES, 0, 1, counter);
        logOk(`  Tree interpolation done: ${intermediates.length} intermediate frames in ${Math.round(performance.now() - tTreeStart)} ms`);

        allRgbaFrames.push(...intermediates);
    }

    // Push the very last anchor frame B
    const lastChw = await urlToChwFloat32(urls[urls.length - 1]);
    allRgbaFrames.push(chwFloat32ToRgba(lastChw));
    logInfo('Pushed final anchor frame B');

    const totalMs = Math.round(performance.now() - tPipelineStart);
    logOk(`=== Interpolation complete ===`);
    logOk(`  Total frames : ${allRgbaFrames.length}`);
    logOk(`  Total time   : ${totalMs} ms  (${(totalMs/1000).toFixed(1)} s)`);
    logInfo('Encoding WebM video…');

    return encodeFramesToVideo(allRgbaFrames);
}

// ── VIDEO ENCODING ────────────────────────────────────────────
/**
 * Draw an array of RGBA Uint8ClampedArrays onto a canvas and
 * record it as video/webm via MediaRecorder.
 *
 * @param {Uint8ClampedArray[]} frames
 * @returns {Promise<string>}  Object URL
 */
function encodeFramesToVideo(frames) {
    return new Promise((resolve, reject) => {
        const canvas = document.createElement('canvas');
        canvas.width  = FRAME_SIZE;
        canvas.height = FRAME_SIZE;
        const ctx = canvas.getContext('2d');

        const stream = canvas.captureStream(VIDEO_FPS);
        const recorder = new MediaRecorder(stream, { mimeType: 'video/webm' });
        const chunks = [];

        recorder.ondataavailable = e => chunks.push(e.data);
        recorder.onstop = () => {
            const blob = new Blob(chunks, { type: 'video/webm' });
            const url  = URL.createObjectURL(blob);
            logOk(`Video blob created: ${(blob.size / 1e3).toFixed(1)} KB`);
            resolve(url);
        };
        recorder.onerror = err => { logErr(`MediaRecorder error: ${err}`); reject(err); };

        recorder.start();
        logInfo(`MediaRecorder started — rendering ${frames.length} frames…`);

        let frameIdx = 0;
        function renderNext() {
            if (frameIdx >= frames.length) {
                recorder.stop();
                logOk('All frames rendered, stopping recorder.');
                return;
            }
            const imgData = new ImageData(frames[frameIdx], FRAME_SIZE, FRAME_SIZE);
            ctx.putImageData(imgData, 0, 0);

            if (frameIdx % 10 === 0) {
                logInfo(`  Rendering frame ${frameIdx + 1}/${frames.length}`);
            }
            frameIdx++;
            requestAnimationFrame(renderNext);
        }

        renderNext();
    });
}

// ── PUBLIC API ───────────────────────────────────────────────
window.loadOnnxModel  = loadOnnxModel;
window.tensorToVideo  = tensorToVideo;
