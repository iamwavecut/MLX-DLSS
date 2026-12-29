# Profiling native inference on Apple Silicon

## Export timings for 0.3.2

The [README](../README.md#performance-on-apple-m2-max) shows median export times on an Apple M2 Max
with 38 GPU cores and 64 GB of unified memory. We used macOS 27.2.1, MLX Swift 0.33.1
and the native CLI from [0.3.2](https://github.com/iamwavecut/MLX-DLSS/releases/tag/v0.3.2).
Each run started a new process. We varied the order of the eight pipelines between rounds.

Both clips use the FFmpeg `testsrc2` pattern at 1920×1080 and 30 fps.
The CLI read ProRes 422 LT and wrote ProRes 422 HQ without audio.
Neural rendering and DLSS SR used temporal history and automatic motion.
The CLI reported VideoToolbox for those runs. All effects used their default settings apart from the specified FG factor.

Each cell lists individual export times in seconds, in run order.
The CLI reports `elapsedSeconds` from opening the input through saving the output.
This includes model setup and excludes process startup. We used the unrounded times for the medians and throughput.

| Pipeline | 30 frames (1 s) | 150 frames (5 s) |
| --- | --- | --- |
| Neural rendering · Small | 11.348, 3.398, 3.308, 3.198, 4.554 | 18.584, 11.555, 15.042 |
| Neural rendering · HT | 5.408, 5.249, 5.121, 5.541, 7.366 | 23.279, 20.691, 22.385 |
| Frame generation 2× | 0.908, 0.889, 0.825, 0.866, 2.521 | 4.430, 3.023, 2.871 |
| Frame generation 4× | 1.537, 1.454, 1.473, 1.464, 1.708 | 5.949, 6.586, 6.630 |
| DLSS SR 2× | 2.946, 2.730, 2.807, 2.820, 2.738 | 10.521, 9.941, 10.329 |
| RTX VSR 2× | 1.393, 1.408, 1.324, 1.297, 1.452 | 5.296, 6.153, 5.200 |
| Small → FG 2× | 3.851, 3.939, 3.677, 3.615, 6.687 | 13.518, 15.741, 13.183 |
| FG 2× → DLSS SR 2× | 6.318, 6.001, 5.842, 6.075, 8.842 | 25.446, 24.662, 25.363 |

We checked the output size and frame count with ffprobe.
For each pipeline and clip length, the first and last runs produced identical decoded video hashes.
Clip length, codec and other work on the Mac can all affect timing.
Setup alone took 7.31 s in the slowest Small run on the 1 s clip.
The 5 s runs for Small alone ranged from 11.56 to 18.58 s.
All three Small + FG runs fell inside that range. The lower median for the
combination does not show that adding FG makes rendering faster.

### Run the benchmark

Build the [native CLI](../README.md#macos-quick-start) and prepare the [weights](../README.md#weights)
for the effect you want to test. Run this example from the repository root with FFmpeg on your path.

```sh
frames=30
work=$(mktemp -d)
ffmpeg -v error -f lavfi -i testsrc2=size=1920x1080:rate=30 -frames:v "$frames" \
  -c:v prores_ks -profile:v 1 -pix_fmt yuv422p10le "$work/input.mov"
for run in 1 2 3 4 5; do
  .build/release/mlxdlss process-video "$work/input.mov" \
    --output "$work/sr-$run.mov" --codec prores --audio off --frames "$frames" \
    --sr-model weights/dlss-sr.srmodel
done
```

For the 5 s clip, set `frames=150` and use `for run in 1 2 3`.
Use the median `elapsedSeconds` from the JSON results. Divide the input frame count by that value for input fps.
The output files stay in `$work`.

For the other pipelines, replace `--sr-model` and its path with the corresponding [CLI options](../README.md#cli).
Use `NeuralRendering.dlssmodel` for HT or set `--factor 4` for 4× frame generation.
For combined runs, pass both sets of options and keep the default order.

### Still images

For the image test, we generated a single 1920×1080 PNG from the same pattern.

    ffmpeg -v error -f lavfi -i testsrc2=size=1920x1080:rate=30 -frames:v 1 "$work/in.png"

Use the [process-image example](../README.md#cli) with this input and a new PNG output path for each run.
For HT, switch to `weights/NeuralRendering.dlssmodel`. For RTX VSR, use `--vsr-weights weights/vsr.safetensors` alone.
Each run includes image decoding, model setup, processing and PNG encoding.
Small and HT used the natural profile and kept the input size. RTX VSR produced a 3840×2160 image.

| Pipeline | Time per image (s) | Median |
| --- | --- | ---: |
| Small | 2.542, 0.869, 0.859, 0.879, 1.152 | 0.88 s |
| HT | 1.579, 1.356, 1.053, 2.981, 2.254 | 1.58 s |
| RTX VSR 2× | 1.012, 0.960, 0.953, 3.246, 1.303 | 1.01 s |

## Earlier benchmarks

The following 12-frame comparisons [predate 0.1.0](https://github.com/iamwavecut/MLX-DLSS/commit/89eaab1b08b14b542284fbdbd11217471086fcae).
They compare release builds on one M2 Max running macOS 27.2
and MLX Swift 0.33.1. The baseline is [a19447e](https://github.com/iamwavecut/MLX-DLSS/commit/a19447ec64d30b506b9a224f88c3ebc16951177c).
Use the same model packages, input and power settings for both builds.
The figures include startup, motion, decode and encode. Other GPUs, codecs,
clip lengths and desktop workloads can change them.

## Whole video

Median milliseconds per **input** frame over four runs per build. Each run
starts a new process and renders the first 12 frames of a 1080p ProRes test
pattern. SR and VSR produce 3840×2160 video. FG produces 23 frames at 2× and
45 at 4×. The combined runs use Small with zero motion. The benchmark checks
decoded pixels, frame counts, motion backend and scene resets.

| Pipeline | Before (ms) | After (ms) | Speedup |
| --- | ---: | ---: | ---: |
| SR, zero motion | 783.36 | 120.75 | 6.49× |
| SR, automatic motion | 836.92 | 158.02 | 5.30× |
| VSR | 138.20 | 55.43 | 2.49× |
| Small, zero motion | 116.10 | 114.12 | 1.02× |
| HT, zero motion | 182.59 | 179.58 | 1.02× |
| Small, automatic motion | 148.11 | 147.13 | 1.01× |
| FG 2× | 44.00 | 42.99 | 1.02× |
| FG 4× | 64.84 | 64.71 | 1.00× |
| Small → FG | 133.20 | 132.19 | 1.01× |
| FG → Small | 200.90 | 198.60 | 1.01× |

All ten comparisons matched. The change to 4× frame generation made no
measurable difference to end-to-end video time. A first pass gave 67.32 →
68.50 ms during other local work. The table uses an isolated follow-up.
Small gains in the combined pipelines are within ordinary desktop variation.

## Where time and memory went

- **DLSS SR.** Each projection used a sequence of eight-wide matrix products,
  conversions and half additions. A SIMD group now holds a 16×16 tile and
  rounds after each eight-wide product. The reduction order also matters for
  normalization and attention. An ordinary full-width multiplication changes
  the filter inputs. With synchronization after each stage, one warm frame
  took about 3.8 ms to prepare, 38 ms across 11 blocks and 31 ms to reconstruct.
- **RTX VSR.** One shader reads the 16 cubic samples, adds the shuffled
  residual and quantizes RGB. Fusing multiply-adds initially changed 2,568
  decoded RGB channels in a 12-frame clip. Disabling contraction and
  reassociation restored the original rounding order. A second shader adds
  the convolution bias in half and computes ELU with a precise exponential.
  The faster exponential differed on 2,235 finite half inputs. The precise
  one matched on all 63,488. With both shaders, the warm 1080p VSR graph
  took 19.72 ms against 96.74 ms with both disabled. At 720p it took
  9.42 ms against 43.34 ms. Each figure is the median of 12 evaluations.
- **Neural rendering.** Store each 8×8 key tile transposed so that eight
  query rows share that work. The one-head block took 8.53 → 7.82 ms at
  1920×1088. The 16-head attention microbenchmark regressed by 0.008 ms at
  60×36. The entire Small network took 64.63 → 62.42 ms, HT 119.53 → 116.10 ms
  at 1920×1088. All 12 raw output digests matched across two networks,
  two inputs and three sizes. Larger MLX command buffers slowed HT to 152 ms.
- **Frame generation.** The second block already holds the interpolated coarse
  prediction. Reusing those channels reduced synthesis from 10.94 to 10.78 ms
  at 2× and from 30.47 to 29.58 ms at 4× in six paired runs on 1080p images.
  Skipping zeros in the output weights did not consistently help. On PyTorch
  MPS the three heads share one interpolated trunk. Combining their
  convolutions changed output values, so they still run separately.

Metal System Trace recorded the following counts for 12 frames, including
setup. Peak allocation is the maximum reported by Metal for the process in
decimal GB. This excludes other memory used by the process. Traces and
synchronized stage timings are separate from the video benchmark.

| Workload | Command buffers before → after | Peak Metal GB before → after |
| --- | ---: | ---: |
| SR, zero motion | 16,910 → 1,238 | 18.01 → 3.51 |
| VSR | 1,010 → 224 | 3.29 → 1.25 |
| Small, zero motion | 428 → 419 | 3.24 → 2.63 |

## Lower-resolution rendering

For a faster preview in the app, reduce **Processing scale** under **More**.
The native `process-image` and `process-video` commands accept
`--processing-scale 0.25` through `4` for neural rendering. The Swift live
input uses [processingScale](live-rendering.md). The default remains 1.
Below 1, the renderer resizes the difference between the network output and
its input and adds it to the full-size source. An identity correction
preserves the original image. Scale changes reset live history.

This changes model output. In a separate 30-frame run on the 1080p pattern,
Small with zero motion took 85.2 ms at 1×, 52.7 ms at 0.5× and 41.5 ms at
0.25×. Decoded RGB PSNR against full processing was 32.1 and 29.4 dB.
At 0.5× a different 720p clip gave only 28.0 dB. PSNR here measures agreement
with this build at 1×. It does not measure perceptual quality.

Reusing the previous correction on alternate frames in an offline simulation
scored 43.5 dB on the 720p clip and 28.9 dB on the 1080p pattern. Individual
channels missed by up to 252 out of 255. The renderer still processes every frame.

## Reproduce

Build each revision in its own checkout and prepare the matching
`mlx.metallib` beside each executable as described in the [README](../README.md).
Use Python 3 and FFmpeg. Supply the local packages for the cases you select.

```sh
ffmpeg -f lavfi -i testsrc2=size=1920x1080:rate=30 -frames:v 30 \
  -c:v prores_ks -profile:v 1 -pix_fmt yuv422p10le /tmp/benchmark.mov
python3 scripts/bench-media.py /tmp/benchmark.mov \
  --baseline ../baseline/.build/release/mlxdlss --weights weights \
  --cases sr-zero sr vsr small ht auto fg fg4 nr-fg fg-nr > /tmp/measurements.jsonl
```

The script reverses execution order on alternate rounds and exits nonzero
for any mismatched case or short input. It writes one JSON record per case
with all timings and decoded SHA-256 digests. The movie hash excludes audio,
container metadata and timestamps. Use `--frames` for longer clips.

For synchronized stage timings, run one build with `MLXDLSS_SR_PROFILE=1`,
`MLXDLSS_VSR_PROFILE=1` or `MLXDLSS_FG_COMPILE=0 MLXDLSS_FG_PROFILE=1`.
See [scripts/bench.sh](../scripts/bench.sh) for neural rendering. For GPU
allocations and submissions use Instruments **Metal System Trace** on the
same command without profiling flags. Keep the trace and model files local.

To isolate changes, set `MLXDLSS_SR_PROJECTION=0` and `MLXDLSS_SR_FUSED=0`
for the reference SR graph or `MLXDLSS_VSR_FUSED_OUTPUT=0` for the reference
cubic composition. Set `MLXDLSS_VSR_ELU=0` for separate bias and ELU.
Use `MLXDLSS_FG_FUSED_INPUTS=0` for separate FG inputs.
Set `MLXDLSS_SR_MODEL` to a local SR package for the Swift test comparing
raw float output across all eight phases and a reset.

## Ideas tested

[Idol MLX](https://github.com/ivanfioravanti/idol-sdk-mlx) inspired the
key layout experiment. [Metal Flash Attention](https://github.com/philipturner/metal-flash-attention)
and [MLX convolution dispatch](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/conv.cpp)
helped narrow the choices of tile size and register use.
The [MiniMax H3 experiments](https://www.reddit.com/r/StableDiffusion/comments/1yfv254/custom_metal_kernels_make_the_minimax_h3_dit_1721/)
suggested pairing interleaved timing with output checks. All measurements
above come from MLX-DLSS.

## Upscaling originals only

With FG and a 2× upscaler, `--upscale-originals-only on` runs the upscaler
once per source frame. Motion is predicted at the input size. A prediction
cell covers four output pixels along each axis. The generator samples both
2× originals with those offsets and blends them using the predicted mask.
The default still upscales every output frame.

On an M2 Max, these are median milliseconds per **input** frame across four
paired runs in alternating order. Each job exported ten 1280×720 frames to
2560×1440 ProRes, including setup, decode and encode. The last columns show
mean absolute differences in decoded RGB8 levels against the default on
the last pair. They measure agreement with that pipeline. There is no
ground-truth high-resolution video in this test.

| Upscaler | FG | Default ms | Originals only ms | Original MAE | Inserted MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| VSR | 2× | 78.04 | 64.76 | 0 | 0.68 |
| VSR | 3× | 158.29 | 85.68 | 0 | 0.65 |
| VSR | 4× | 127.06 | 98.20 | 0 | 0.66 |
| SR, zero motion | 2× | 134.75 | 102.13 | 0.81 | 1.31 |
| SR, zero motion | 3× | 173.82 | 110.23 | 0.92 | 1.35 |
| SR, zero motion | 4× | 242.96 | 127.77 | 0.98 | 1.40 |
| SR, VideoToolbox | 4× | 310.26 | 167.40 | 1.63 | 1.85 |

Compare within a row. Short jobs are sensitive to background load, especially
the 3× VSR runs. Frame counts and presentation times matched in all seven
pairs of settings. SR sees a different history, so even originals can change.
Differences concentrate on moving edges and disocclusions. In the automatic
4× run, the average of the inserted frames' 99th-percentile absolute errors
was 9.5 RGB8 levels on a four-pixel sampling grid.

To reproduce the automatic-motion comparison with locally prepared weights,
use the top-left view of the repository's validation video.

```sh
ffmpeg -i docs/assets/frame-generation-validate.mp4 \
  -vf 'crop=480:270:0:0,scale=1280:720:flags=lanczos' -frames:v 36 \
  -c:v prores_ks -profile:v 1 -pix_fmt yuv422p10le sample.mov
for mode in off on; do
  .build/release/mlxdlss process-video sample.mov --output "fg-$mode.mov" \
    --framegen-weights weights/framegen.safetensors --factor 4 \
    --sr-model weights/dlss-sr.srmodel --motion automatic --audio off \
    --codec prores --frames 10 --upscale-originals-only "$mode"
done
```

Use unique output paths on repeats. For per-frame comparisons pass
`-fps_mode passthrough` to FFmpeg and verify timestamps before pairing frames.
Replace the SR package with `--vsr-weights weights/vsr.safetensors` for VSR.

### Default paths compared with v0.1.0

- FG skips the last RGB residual branch only during interpolation. The
  `synthesize` API still returns all eight channels. Four interleaved runs
  of 24 warm iterations at 1080p took 13.64 → 12.41 ms at 2×, 25.99 → 24.17 ms
  at 3× and 34.49 → 31.79 ms at 4×. All six output PNGs matched byte for byte.
  Set `MLXDLSS_FG_MOTION_ONLY=0` to use the full prediction.
  Faster synthesis did not consistently speed up ProRes export. Over six
  paired 30-frame runs, 2× export regressed from 36.23 to 51.90 ms per input
  frame while 4× improved from 71.05 to 61.67 ms. Most of the 2× difference
  was in the writer. Compare the JSON stage timings on your hardware.
- SR specializes fixed resource bindings after checking the local shader
  digest. On two 720p clips the synchronized reconstruction stage took
  14.70 → 10.96 ms across two passes, excluding two frames per clip for
  warmup. Raw RGB float bits matched on all 24 frames. For 12-frame
  1080p-to-4K video exports, zero motion took 156.33 → 135.27 ms per input
  frame. Automatic motion was roughly flat at 184.12 → 185.87 ms.
  Set `MLXDLSS_SR_BINDINGS=0` to use the original bindings.

## Shared frame work

These measurements compare native release builds with v0.2.0 on one
M2 Max. Export times include setup, decoding and encoding. Stage timers
can overlap, so their sum can exceed elapsed time.

- Standalone temporal SR reads the next frame and estimates motion while
  the current frame upscales and the preceding result goes to the writer.
  History advances in order. With automatic motion and ProRes output,
  four interleaved pairs gave median times of 68.77 → 57.84 ms per input
  at 854×478 (24 frames) and 157.45 → 118.58 ms at 1920×1080 (15 frames).
  Decoded frame hashes, timestamps and reset counts matched. VSR and zero
  motion stay sequential by default. Set `MLXDLSS_SR_PIPELINE=0` to
  serialize SR or `1` to test overlap on a standalone upscaler.
- The SR shader produces half-precision history. Keeping it in that format
  saves 136.9 MB for 1080p input. Samples are promoted before filtering.
  The external-weight test compares all eight phases and a reset with the
  float history path. Set `MLXDLSS_SR_HALF_HISTORY=0` to isolate the change.
- For one pair, FG computes box means and photometric error once. At 3×
  and 4× it shares the phase-independent dot products of the first
  convolution. Four interleaved runs of 24 warm iterations at 1080p gave
  median network times of 20.39 → 17.87 ms at 3× and 29.94 → 25.58 ms
  at 4×. Every output PNG matched. In short 12-frame ProRes jobs, 4×
  at 1126×638 took 45.31 → 48.82 ms per input despite faster inference.
  Set `MLXDLSS_FG_SHARED_PAIR=0` to expand the pair again.

In separate Metal System Traces of 12 ProRes frames at 1080p, peak Metal
allocation dropped from 3,514 to 3,103 MB for zero-motion SR and from
1,074 to 775 MB for FG 4×. These are allocator peaks for the process.

The optional `MLXDLSS_FG_AUTOTUNE=1` times four first-layer layouts on
an 864×480 probe. It rejects layouts that change any half bits on the
probe and stores the fastest median in user defaults by device, GPU
architecture, OS version and phase count. The first call pays for tuning.
The default uses fixed layouts with dynamic dimensions. Compiling a
separate Metal variant per padded width cost about 56 ms for the first
call and gave no consistent advantage over the dynamic kernel.

To compare export paths, use distinct destinations and alternate the
two builds. Test the experimental motion path by running the same command
with `--reuse-fg-motion off` and `on`. Check edges exposed by moving
objects, scene cuts and small text. Compare decoded frames against a
high-frame-rate source if available.

```bash
.build/release/mlxdlss process-video input.mov --output joint.mov \
  --sr-model weights/dlss-sr.srmodel --framegen-weights weights/framegen.safetensors \
  --factor 4 --upscale-originals-only on --reuse-fg-motion on \
  --audio off --codec prores
```

For this optional path, two 640×360 clips each supplied 12 originals
and 33 withheld timestamps. Four exports per mode gave 114.39 → 76.84
and 110.89 → 74.11 ms per input frame, including startup. On the first
clip, mean PSNR against the higher-rate reference after ProRes export
rose from 23.36 to 23.80 dB, but mean absolute change in the RGB error
between adjacent frames rose from 16.76 to 17.02 on a 0–255 scale.
On the synthetic clip, mean error in newly exposed regions was 10.24
with automatic motion, 10.22 with FG and 10.23 with zero motion. Both
motion estimators detected three cuts in a separate clip. These small
samples do not establish which estimator works best on other content.

## Packed SR attention

The Metal path batches attention heads within each window. It reads queries
and keys from the packed projection, including the transposed key access.
Each head contributes 32 channels to the output projection in the original
order. The accumulator still rounds to half after every eight products.
The number of windows is a runtime parameter. No per-resolution tuning is
needed. Set `MLXDLSS_SR_PACKED=0` to run the separate heads.

On one M2 Max, three paired ProRes exports per case in the same release
build gave the following median milliseconds per input frame, including
setup. All decoded frames and presentation timestamps matched.

| Input | Frames | Motion | Separate | Packed |
| --- | ---: | --- | ---: | ---: |
| 854×478 | 20 | Zero | 42.69 | 40.25 |
| 854×478 | 20 | Automatic | 54.94 | 52.37 |
| 1280×720 | 16 | Zero | 63.47 | 61.72 |
| 1920×1080 | 12 | Automatic | 128.49 | 127.14 |

The 1080p difference is within run-to-run variation. In one Metal System
Trace per build on a 12-frame 1080p zero-motion export, command buffer
submissions fell from 1,203 to 1,064 and peak Metal allocations from
3,103 to 3,071 MB. In isolated network tests, batched intermediates
sometimes increased peak MLX memory, especially on smaller frames.

## SR inference and video export in 0.3.2

The feed-forward projection applies the activation to its rounded half
result before writing to memory. Between attention blocks, the next window
reads the previous tiles directly. Reflection still uses the cropped image
boundaries, including on skip connections. Both paths use the dimensions
of the current frame.

Video input supplies constant depth. The preparation kernel can read the
center motion vector directly. For the verified reconstruction shader,
each thread can keep its last point sample of the current frame. The sample
expires when the thread finishes. The encoder reads the four-channel SR
output directly and writes opaque pixels into its IOSurface. Public RGB
output and intermediate frames used by frame generation keep three channels.

VideoToolbox can reuse Core Video buffers for its input resize and vector
fields. A live buffer stays leased until the last consumer releases it.
Inputs already at the working size skip the resize. In a separate test,
the skipped pass took 0.58 ms at 640×480 and 0.70 ms at 960×540. Acquiring
two vector buffers took about 0.02 ms from the pool and 0.11–0.12 ms
with fresh allocations. These are isolated costs on one M2 Max. The
time for the full optical flow estimator varied more than those savings.

To compare paths in a fresh process, set one of these variables to `0`.

| Variable | Work controlled |
| --- | --- |
| `MLXDLSS_SR_FFN` | Apply the activation inside the projection |
| `MLXDLSS_SR_TILES` | Transfer data directly between windows |
| `MLXDLSS_SR_SAMPLES` | Specialize constant depth and reuse point samples |
| `MLXDLSS_SR_RGBA` | Pack the SR output without a separate RGB array |
| `MLXDLSS_FLOW_IDENTITY` | Skip a same-size VideoToolbox resize |
| `MLXDLSS_FLOW_POOL` | Pool VideoToolbox resize and flow buffers |
| `MLXDLSS_QUEUE_CACHE` | Keep one model set within an app export queue |

On the same M2 Max, the table below shows median milliseconds for one
evaluated SR call with RGB output and zero motion. Each column uses four
warmed passes of ten measured frames per size. The middle columns enable
one change at a time. Decoding, motion estimation and encoding are outside
this measurement.

| Input | 0.3.1 | FFN | Sampling and depth | Windows | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| 533×257 | 8.68 | 8.43 | 8.93 | 8.45 | 8.31 |
| 854×478 | 14.32 | 13.83 | 14.22 | 13.81 | 13.53 |
| 1126×638 | 22.14 | 20.93 | 21.87 | 21.71 | 20.73 |
| 721×1279 | 28.74 | 27.71 | 28.76 | 28.29 | 26.78 |
| 1280×720 | 28.69 | 27.50 | 28.54 | 28.02 | 26.61 |
| 1920×1080 | 58.99 | 56.16 | 58.69 | 57.52 | 54.24 |

An extra pass with motion between −9 and 9 input pixels compared float
RGB and the color, luma and hidden history tensors bit for bit with 0.3.1.
All 432 comparisons matched across nine sizes, four settings and twelve
frames, including all eight phases and a reset. This checks for added
temporal changes on the tested sequences.

For queues of six short ProRes exports, median elapsed time over three
trials went from 4.04 to 2.38 seconds with SR, 5.27 to 3.85 seconds with
2× frame generation and SR, and 1.03 to 0.98 seconds with 4× frame
generation. VSR alone went from 0.95 to 0.97 seconds. Each job read
six frames, with two changes of input size per queue. The savings come
mainly from setup and diminish as clip length increases.
