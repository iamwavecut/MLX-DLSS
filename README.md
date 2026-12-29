# MLX-DLSS

Run DLSS neural rendering and frame generation on Apple Silicon. Upscale video 2× with DLSS SR or RTX VSR.
The macOS app and CLI use MLX and Metal. The [Python package](python/README.md) supports neural rendering
and frame generation on CPU and GPU with PyTorch.

[Performance](#performance-on-apple-m2-max) · [macOS quick start](#macos-quick-start) · [Weights](#weights) · [CLI](#cli) · [Web and Python](#web-and-python) · [Releases](https://github.com/iamwavecut/MLX-DLSS/releases)

This independent, experimental port processes images, videos and [in-memory frames](docs/live-rendering.md).
It has no built-in game integration. You need your own NVIDIA libraries to [prepare the models](#weights).
The project includes no vendor binaries or weights.

![Neural rendering on the same image with default and adjusted settings](docs/assets/neural-rendering-control.png)

[Watch the frame generation comparison](https://github.com/user-attachments/assets/ce94f426-910b-4556-bdf9-662cbdd5933a)

## Performance on Apple M2 Max

**MLX-DLSS [0.3.2](https://github.com/iamwavecut/MLX-DLSS/releases/tag/v0.3.2)** · 38-core GPU · 64 GB unified memory · macOS 27.2.1 · MLX Swift 0.33.1

We timed full exports of a **1920×1080 test pattern at 30 fps** with the native CLI.
Each run read ProRes 422 LT and wrote ProRes 422 HQ without audio.
Times include setup, decoding, motion estimation where applicable, processing and encoding.

| Pipeline | Output size | 1 s clip | 5 s clip | Input fps (5 s) |
| --- | ---: | ---: | ---: | ---: |
| Neural rendering · Small | 1080p | 3.40 s | 15.04 s | 10.0 |
| Neural rendering · HT | 1080p | 5.41 s | 22.39 s | 6.7 |
| Frame generation 2× | 1080p | 0.89 s | 3.02 s | 49.6 |
| Frame generation 4× | 1080p | 1.47 s | 6.59 s | 22.8 |
| DLSS SR 2× | 4K | 2.81 s | 10.33 s | 14.5 |
| RTX VSR 2× | 4K | 1.39 s | 5.30 s | 28.3 |
| Small → FG 2× | 1080p | 3.85 s | 13.52 s | 11.1 |
| FG 2× → DLSS SR 2× | 4K | 6.07 s | 25.36 s | 5.9 |

Times are medians of five runs for the 1 s clip and three for the 5 s clip. 4K means 3840×2160.
**Input fps** is 150 source frames divided by the median export time for the 5 s clip.
Frame generation (FG) inserts frames between originals. From 150 inputs it writes 299 frames at 2× or 597 at 4×.

Small took 11.56–18.58 s on the 5 s clip. All three Small → FG runs fell within that range.
See [all timings and reproduction steps](docs/performance.md#export-timings-for-032).

We also exported one **1920×1080 PNG** five times per mode.
Median times were **0.88 s** for Small, **1.58 s** for HT, and **1.01 s** for RTX VSR 2×.

A [warm DLSS SR call](docs/performance.md#sr-inference-and-video-export-in-032) took **54.24 ms** per 1080p input frame with zero motion and no video I/O.
In a separate app test, model reuse cut six short DLSS SR exports from **4.04 s to 2.38 s**.

## macOS quick start

Use Apple Silicon, macOS 26 or later and Xcode with Swift 6.3 or later.
If SwiftPM does not compile the MLX Metal library, the [build script](scripts/prepare-mlx-metallib.sh) also needs CMake and Ninja.

```sh
scripts/build-native-app.sh
open '.build/MLX DLSS.app'
```

1. Select your [prepared models](#weights) in **Settings → Models** (⌘,).
2. Drop images or videos into the window. Enable the effects you want in the inspector.
3. Compare the preview with the original (⌘1–⌘4). Use ⌥← and ⌥→ to step through video frames.
4. Press ⌘↩ to process the queue or ⌘. to stop it.

Temporal preview uses up to three preceding frames. Export uses the full sequence.
If you enable frame generation, it runs only during export.
Under **Super Resolution**, choose **DLSS SR** for temporal video upscaling or **RTX VSR** to upscale each frame independently.
Stills use RTX VSR.

The app includes the CLI and Metal library. It runs without Python or FFmpeg after model preparation.

![Native macOS app with a split preview, filmstrip and inspector](docs/assets/native-app.png)

## Weights

Use a Python 3.10+ virtual environment for model preparation. Run the commands from the repository root.
Prepare only the models you need.

| Effect | Supported source | Native model in `weights/` |
| --- | --- | --- |
| Neural rendering (NR) · HT | `nvngx_dlssnr.dll` 310.8.0.0 or 310.9.16.0 | `NeuralRendering.dlssmodel` (71 blocks) |
| Neural rendering · Small | `nvngx_dlssnr.dll` 310.9.16.0 | `NeuralRendering-Small.dlssmodel` (31 blocks) |
| Frame generation | `nvngx_dlssg.dll` 310.8.0 or 310.9.16, or `libnvidia-ngx-dlssg.so.310.7.0` | `framegen.safetensors` |
| RTX VSR 2× | `libnvidia-ngx-vsr.so.1.8.2` | `vsr.safetensors` |
| DLSS SR 2× | `libnvidia-ngx-dlss.so.310.7.0` and a CUDA capture | `dlss-sr.srmodel` |

```sh
python3 -m pip install ./python
mkdir -p weights
```

For neural rendering, `all` extracts every network in the DLL. It also writes `.safetensors` files for PyTorch.
The app prefers Small when both packages are available. You can switch networks in Settings.

```sh
mlxdlss-weights sha256 nvngx_dlssnr.dll
mlxdlss-weights all nvngx_dlssnr.dll weights/
```

For frame generation or RTX VSR, use the matching command.

```sh
mlxdlss-weights extract-fg nvngx_dlssg.dll weights/framegen.safetensors
mlxdlss-weights extract-vsr libnvidia-ngx-vsr.so.1.8.2 weights/vsr.safetensors
```

**DLSS SR requires a one-time CUDA capture** from the original Linux library.
Follow the [model preparation guide](docs/super-resolution.md#model-preparation) to package it.
The Mac can run the resulting model locally. This port supports preset K, LDR and 2× scaling.

## CLI

The app build creates `.build/release/mlxdlss`. Choose a new output path for each run. The CLI preserves existing files.

```sh
bin=.build/release/mlxdlss
"$bin" process-image in.png --output rendered.png --model weights/NeuralRendering-Small.dlssmodel
"$bin" process-video in.mp4 --output rendered.mp4 --model weights/NeuralRendering-Small.dlssmodel
"$bin" process-video in.mp4 --output interpolated.mp4 --framegen-weights weights/framegen.safetensors --factor 2
"$bin" process-video in.mp4 --output sr.mp4 --sr-model weights/dlss-sr.srmodel
"$bin" process-video in.mp4 --output vsr.mp4 --vsr-weights weights/vsr.safetensors
```

Video defaults to H.264 with audio, temporal history and automatic motion.
The native video pipeline sends 8-bit SDR frames to the encoder. PNG and TIFF support 16-bit output.

Combine `--model` with `--framegen-weights` to render before interpolation. Use `--order fg-nr` to reverse the order.
Add one upscaler to process the result. FG supports factors from 2 to 16.

> [!NOTE]
> Check the end of the audio if you use `--slow-motion on`.
> On macOS 27.2.1, a 2× stretch test sometimes replaced the last 64 ms of a tone with silence.

<details>
<summary>Rendering controls and optional export modes</summary>

| NR control | Default | Options |
| --- | --- | --- |
| `--profile` | `natural` for images, `standard` for video | `standard`, `natural`, `cinematic`, `neutral` |
| `--processing-scale` | 1 | 0.25–4. [Lower resolutions](docs/performance.md#lower-resolution-rendering) reduce model work. |
| `--detail-strength` | 1 | 0–8 |
| `--colour-strength` | 1 | 0–4 |
| `--detail-radius` | 4 | 0.5–64 |
| `--intensity` | 1 | 0–2 |

With FG and either upscaler, `--upscale-originals-only on` upscales the originals and interpolates between them.
It requires the default `nr-fg` order and can change fine detail and temporal history.
[Compare the two paths](docs/performance.md#upscaling-originals-only).

Add `--reuse-fg-motion on` to reuse FG motion estimates with `--upscale-originals-only on`.
This experimental mode requires temporal DLSS SR, automatic motion and no NR.
It can affect [edges and scene cuts](docs/performance.md#shared-frame-work).

</details>

## Web and Python

```sh
python3 -m pip install './python[web,video]'
mlxdlss-web
```

Open [the local web UI](http://127.0.0.1:8181) and select the backend and models in **Settings**.
For Metal on macOS 26+, [build the native CLI](#macos-quick-start) first.
With Metal, the web UI offers RTX VSR for images and DLSS SR for video.
Portable video processing and side-by-side export comparisons require FFmpeg and ffprobe.

See the [Python guide](python/README.md) for PyTorch, custom FFmpeg filters, RGB16 video and the Python API.

<details>
<summary>Web preview and export controls</summary>

![Web UI with temporal preview and video export controls](docs/assets/web-video.png)

</details>

## Reference checks

These comparisons use specific NVIDIA captures. They do not establish parity across models, scenes or operating systems.

| Test | Result |
| --- | --- |
| [HT neural rendering](docs/recovery-notes.md), five game crops at 1152–1408 px | Mean absolute error 0.0041–0.0048 |
| [Frame generation](docs/frame-generation.md), captured interpolation output | 59.9 dB PSNR, maximum channel error 3/255 |
| [RTX VSR](docs/super-resolution.md#reference-checks), 1080p still upscaled to 4K | Maximum channel error 2/255 |
| [DLSS SR](docs/super-resolution.md#dlss-super-resolution), eight moving 512×384 frames upscaled to 1024×768 | 59.8–72.2 dB PSNR |

[Small](docs/recovery-notes.md#the-small-fp8-network) has no direct NVIDIA comparison yet.
In the DLSS SR test, rare local channel errors reached 0.19 despite the high PSNR.

## Development

- [Live rendering in Swift, C and Python](docs/live-rendering.md)
- [Swift API, media options and preview](docs/embedding.md#native-media-and-live-preview)
- [Profiling and earlier benchmarks](docs/performance.md) · [Model recovery](docs/recovery-notes.md) · [Research](docs/research/)

Run `scripts/verify.sh` on Apple Silicon for tests, builds and the public tree audit.
Use `scripts/verify-local.sh` to include your local weights.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Publication](PUBLICATION.md) · [Notice](NOTICE) · [Apache 2.0](LICENSE)

Keep weights and captures outside Git. Extracted models retain the vendor's terms and must not be redistributed.

> **A note for the NVIDIA reader.** This port was worked out on a laptop and on
> GPU instances rented by the hour, some of which even booted. A pair of DGX
> Sparks would have replaced the rentals and would have a steady job here,
> with experiments like this one and the pet projects queued behind it.
> Hit me up on X [@WaveCut](https://x.com/WaveCut).
