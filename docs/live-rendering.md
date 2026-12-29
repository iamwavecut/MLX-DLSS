# Live rendering and in-memory clips

Use one `LiveRenderSession` per video stream. The session keeps the renderer,
motion estimator and temporal history between calls. Use a new session to
change the model or the depth convention.

## Swift

Link `DLSSMedia`, `DLSSMLX` and `DLSSCore`. Supply a local model package.
The host must finish writing each input buffer before submission.

```swift
import CoreVideo
import DLSSCore
import DLSSMLX
import DLSSMedia
import Foundation

func render(_ buffer: CVPixelBuffer, index: UInt64, session: LiveRenderSession)
  async throws -> MLXVideoFrame? {
  let frame = try MLXVideoFrame(pixelBuffer: MLXPixelBuffer(buffer))
  let input = LiveRenderInput(frame: frame,
    context: .init(streamID: 1, frameIndex: index),
    controls: NeuralRenderingControlProfile.natural.featureControls)
  guard let result = try await session.submit(input) else { return nil }
  print(result.context.frameIndex, result.historyReset, result.latency)
  return result.frame
}
```

Create the session once with `try LiveRenderSession(packageURL: modelURL)`.
Call `await session.finish()` after the final submission. Use
`MLXPixelBufferWriter` for video output or `copyRGBData()` for packed float32 RGB.

The worker uses a separate MLX GPU stream. It processes one frame at a time
and keeps only the newest waiting frame. A replaced submission returns
`nil`. Count these results to measure drops. The worker does not infer a
capture timestamp. Latency starts at submission and ends when the GPU has
evaluated the output. It excludes capture, input conversion and presentation.

Await each call before you submit the next frame to keep every frame. For
live capture, submit in capture order and use the original frame indices.
A gap, a scene cut or a change in size, stream ID, motion source or processing
scale clears history. Pass `.seek` or `.sceneCut` in the frame context when the host
knows about a discontinuity. A style or intensity change keeps history.

To [trade model detail for speed](performance.md#lower-resolution-rendering),
declare the Swift input with `var` and set `input.processingScale = 0.5`
before submission. The default is 1. Keep depth, motion and masks at source
resolution. The session returns a full-size frame.

| Motion input | Data to supply |
| --- | --- |
| `.estimate` | RGB only. Automatic mode uses VideoToolbox or Vision. |
| `.shared(field)` | An estimate from `NativeOpticalFlow.prepare`. Use `try field.resampled(width:height:)` to share it across sizes. |
| `.engine(guides)` | Two float32 UV offsets and one float32 depth per pixel, in separate packed planes. |
| `.zero` | No movement. Use this for reproducible comparisons. |

Pass `.shared(nil)` for the first frame from a shared estimator. Keep that
estimator on the capture stream to prepare motion while an earlier frame
renders. The built-in `.estimate` mode runs flow and inference in sequence
on the session worker. Reset an external estimator after a seek or a gap.

For `MLXEngineGuides`, use the source width and height. The offsets point
from the current pixel to its position in the previous frame. Divide pixel
offsets by the source width and height. The runtime clamps offsets to
[-2, 2] UV units before sampling. Correct the sign first if the
engine exports forward vectors. The renderer selects motion at the closest
depth in the center and four diagonal samples. Set `depthInverted: true`
when larger depth means closer. Both planes must contain finite values.

Supply an optional `protectionMask` with one byte per source pixel. A value
of 255 restores the source after composition. A value of 0 keeps the effect.
Use intermediate values for soft edges. The host supplies the HUD or face
mask. The mask only affects display output. It does not remove the region
from the model input or its history.

## C and C++

Build the library and run the [example](../Examples/LiveC/main.c) on macOS
with the local Small package. Keep `mlx.metallib` beside the executable.

```sh
swift build -c release --product DLSSLiveC
bin="$(swift build -c release --show-bin-path)"
MLXDLSS_PREPARE_SKIP_SWIFT_BUILD=1 MLXDLSS_BUILD_CONFIGURATION=release \
  scripts/prepare-mlx-metallib.sh "$bin"
clang -Wall -Werror Examples/LiveC/main.c -L"$bin" -Wl,-rpath,"$bin" -lDLSSLiveC -o "$bin/live-example"
"$bin/live-example" weights/NeuralRendering-Small.dlssmodel
```

The [C header](../Examples/LiveC/mlxdlss_live.h) defines a synchronous
interface. Serialize calls on a host worker. The bridge copies input data
and writes RGB back only after success. It does not share Metal textures
with the engine. Destroy the session after the final call returns.

## Python

Load the torch models once. Each call to `iter_frames` starts a new clip.
Pass an iterable of HWC frames or NHWC batches. Inputs can be NumPy arrays
or torch tensors, with uint8 components or floats in [0, 1].

```python
from mlxdlss import ConvertOptions, FrameGenerator, FrameGenOptions, NeuralRenderingPipeline, iter_frames

nr = NeuralRenderingPipeline.from_safetensors("weights/NeuralRendering-Small.dlssmodel/weights.safetensors")
fg = FrameGenerator.from_safetensors("weights/framegen.safetensors")

def process(batches, check_cancel):
    return iter_frames(batches, pipeline=nr, generator=fg, order="nr-fg",
                       rendering=ConvertOptions(motion="zero"),
                       generation=FrameGenOptions(factor=2, batch=2),
                       cut_before=[120], check_cancel=check_cancel)
```

Consume the iterator as it yields float32 HWC NumPy frames. The host can
raise from `check_cancel` or call `close()` on the iterator. Input and
output cross CPU memory. The stages bound their working sets by batch size.
The iterator reads one source frame ahead to detect scene boundaries.

Use `fg-nr` to enhance the generated frames too. For a nonempty clip with
N source frames and generation factor F, both orders yield 1 + (N − 1) × F
frames. On a cut before source frame 120, the renderer holds frame 119 for
the intermediate phases and starts new history at frame 120. Cut indices
start at zero. Set `cut_threshold` to detect cuts by mean absolute RGB
change. This option is off by default. Temporal rendering also performs
its own history check. That check alone does not split generation pairs.

## Integration notes

- [DLSSMac](https://github.com/Mappsnet7/DLSSMac/blob/main/docs/ARCHITECTURE.md)
  uses engine motion when available and estimates flow otherwise. Its
  presentation queue preserves order. This library lets a live host drop
  waiting work to limit latency.
- [ISS for Mac](https://github.com/satperm/iss_mac_port/blob/HEAD/port/tlgnr/TlgNR.swift)
  calls Swift from native code with motion, reversed depth and live controls.
  Existing hosts must adapt their function calls to the new C header.
- [ComfyUI-MLX-DLSS](https://github.com/Vodrin/ComfyUI-MLX-DLSS/blob/HEAD/nodes.py)
  uses the Python implementation and supports both effect orders. The
  iterator is independent of the node host and does not include its custom
  TensorRT backend.

These projects informed the API. The tests use synthetic inputs and local
models. They do not run the third-party apps.

## Experiments for later releases

- **HDR** needs an explicit transfer function, headroom and metadata
  round-trip tests. RGBA16F storage alone does not establish HDR support.
- **FG Lite** needs reference frames and an independent comparison for the
  [blend step](frame-generation.md). The current generator uses the full model.
- **Asynchronous reprojection** needs motion across every skipped interval,
  occlusion checks and a limit on result age. The current session returns
  only results for the frame it processed.
