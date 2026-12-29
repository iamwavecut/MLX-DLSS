import Foundation
import MLX

/// One-launch 3×3 convolution for the frame generation blocks: bias, the
/// clamped LeakyReLU, an optional residual add and an optional 2×2 mean pool
/// happen in the epilogue, so a block's layer costs one kernel instead of the
/// four to six MLX dispatches of the operation chain. NHWC, fp16 in/out,
/// fp32 accumulation; channel counts are multiples of 8 (inputs are padded).
enum FrameGenerationFusedConv {
  /// `MLXDLSS_FG_FUSED=0` runs the MLX convolutions (diagnostics).
  nonisolated(unsafe) static var enabled: Bool = ProcessInfo.processInfo.environment["MLXDLSS_FG_FUSED"] != "0"
  /// Fold the linear output head's bilinear input fetch into the convolution.
  nonisolated(unsafe) static var fusedUpsampleEnabled: Bool = ProcessInfo.processInfo.environment["MLXDLSS_FG_FUSED_UPSAMPLE"] != "0"

  static let kernel = MLXFast.metalKernel(
    name: "mlxdlss_fg_conv3x3",
    inputNames: ["input", "weight", "bias", "residual", "params"],
    outputNames: ["out"],
    source: #"""
      // params = [height, width, outHeight, outWidth, batch]; channels and epilogue are specialized.
      //   flags bit 0: activation (leaky 0.01, clamp ±6), bit 1: add residual, bit 2: 2x2 mean pool, bit 3: flow and mask only.
      // One thread per (sample, output pixel, group of 8 output channels).
      // weight layout: [tap 9][cin/4][cout] half4  (4 input channels per half4).
      const uint index = thread_position_in_grid.x;
      const int height = int(params[0]);
      const int width = int(params[1]);
      const int cin = inputChannels;
      const int cout = outputChannels;
      const uint flags = epilogueFlags;
      const int outHeight = int(params[2]);
      const int outWidth = int(params[3]);
      const uint batch = params[4];
      const int groups = cout / 8;
      const uint total = uint(outHeight * outWidth * groups) * batch;
      if (index >= total) { return; }
      const int group = int(index % uint(groups));
      const int pixel = int(index / uint(groups));            // global over the batch
      const int n = pixel / (outHeight * outWidth);
      const int local = pixel % (outHeight * outWidth);
      const int oy = local / outWidth;
      const int ox = local % outWidth;
      const bool pool = (flags & 4u) != 0u;
      const int span = pool ? 2 : 1;
      // The motion projection writes eight lanes but only computes five.
      const int active = (flags & 8u) ? 5 : 8;
      const int cin4 = cin / 4;
      const int sourceHeight = height / inputScale, sourceWidth = width / inputScale;
      const device half4* input4 = (const device half4*)input + n * sourceHeight * sourceWidth * cin4;
      const device half* res = residual + n * height * width * cout;
      const device half4* weight4 = (const device half4*)weight;
      float acc[8];
      for (int c = 0; c < 8; ++c) { acc[c] = 0.0f; }
      for (int sy = 0; sy < span; ++sy) {
        for (int sx = 0; sx < span; ++sx) {
          const int y = oy * span + sy;
          const int x = ox * span + sx;
          float part[8];
          for (int c = 0; c < 8; ++c) { part[c] = 0.0f; }
          for (int tap = 0; tap < 9; ++tap) {
            const int iy = y + tap / 3 - 1;
            const int ix = x + tap % 3 - 1;
            if (iy < 0 || iy >= height || ix < 0 || ix >= width) { continue; }
            const device half4* w = weight4 + (tap * cin4) * cout + group * 8;
            for (int k = 0; k < cin4; ++k) {
              float4 v;
              if (inputScale == 2) {
                const float sx = max((float(ix) + 0.5f) * 0.5f - 0.5f, 0.0f);
                const float sy = max((float(iy) + 0.5f) * 0.5f - 0.5f, 0.0f);
                const int x0 = min(int(sx), sourceWidth - 1), x1 = min(x0 + 1, sourceWidth - 1);
                const int y0 = min(int(sy), sourceHeight - 1), y1 = min(y0 + 1, sourceHeight - 1);
                const float tx = sx - float(x0), ty = sy - float(y0);
                const float4 v00 = float4(input4[(y0 * sourceWidth + x0) * cin4 + k]);
                const float4 v01 = float4(input4[(y0 * sourceWidth + x1) * cin4 + k]);
                const float4 v10 = float4(input4[(y1 * sourceWidth + x0) * cin4 + k]);
                const float4 v11 = float4(input4[(y1 * sourceWidth + x1) * cin4 + k]);
                v = float4(half4((1 - tx) * (1 - ty) * v00 + tx * (1 - ty) * v01 + (1 - tx) * ty * v10 + tx * ty * v11));
              } else {
                v = float4(input4[(iy * width + ix) * cin4 + k]);
              }
              const device half4* wk = w + k * cout;
              for (int c = 0; c < active; ++c) {
                part[c] += dot(v, float4(wk[c]));
              }
            }
          }
          for (int c = 0; c < active; ++c) {
            float value = part[c] + float(bias[group * 8 + c]);
            if (flags & 1u) { value = clamp(value < 0.0f ? value * 0.01f : value, -6.0f, 6.0f); }
            if (flags & 2u) { value += float(res[((y * width + x) * cout) + group * 8 + c]); }
            acc[c] += value;
          }
        }
      }
      const float scale = pool ? 0.25f : 1.0f;
      for (int c = 0; c < 8; ++c) {
        out[(pixel * cout) + group * 8 + c] = acc[c] * scale;
      }
      """#
  )

  /// simdgroup-matrix version: a threadgroup computes a run of 16 output pixels along a
  /// row for every output channel; each simdgroup owns 16 channels and accumulates
  /// 2x2 8x8 tiles over the 9 taps and the input channels in chunks of 8, so a weight
  /// tile is loaded once per 16 pixels instead of once per pixel. Input is the
  /// zero-padded image with width rounded to 16 (one border plus a slack row).
  static let simdKernel = MLXFast.metalKernel(
    name: "mlxdlss_fg_conv3x3_sg",
    inputNames: ["input", "weight", "bias", "residual", "params"],
    outputNames: ["out"],
    source: #"""
      // params = [height, width, batch]; weight layout [tap*cin + ci][cout] halves.
      const int height = int(params[0]);
      const int width = int(params[1]);
      const int cin = inputChannels;
      const int cout = outputChannels;
      const uint flags = epilogueFlags;
      const int batch = int(params[2]);
      const int paddedWidth = ((width + 15) / 16) * 16 + 2;
      const uint simdgroupsPerTile = uint(cout / 16);
      const uint sg = simdgroup_index_in_threadgroup;
      const uint lane = thread_index_in_simdgroup;
      const int tilesPerRow = (width + 15) / 16;
      const int tilesPerSample = tilesPerRow * height;
      const int n = int(threadgroup_position_in_grid.x) / tilesPerSample;
      const int tile = int(threadgroup_position_in_grid.x) % tilesPerSample;
      const int ty = tile / tilesPerRow;
      const int x0 = (tile % tilesPerRow) * 16;
      if (n >= batch || sg >= simdgroupsPerTile) { return; }
      const int n0 = int(sg) * 16;
      threadgroup float scratch[6 * 16 * 16];
      simdgroup_float8x8 acc[2][2];
      for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
      simdgroup_half8x8 a[2];
      simdgroup_half8x8 b[2];
      const device half* in = (const device half*)input + n * (height + 3) * paddedWidth * cin;
      const device half* w = (const device half*)weight;
      const uint sampleOffset = uint(n * height * width * cout);
      for (int tap = 0; tap < 9; ++tap) {
        const int dy = tap / 3, dx = tap % 3;
        const device half* rowBase = in + ((ty + dy) * paddedWidth + (x0 + dx)) * cin;
        const device half* wBase = w + (tap * cin) * cout + n0;
        for (int c0 = 0; c0 < cin; c0 += 8) {
          simdgroup_load(a[0], rowBase + c0, ulong(cin));
          simdgroup_load(a[1], rowBase + 8 * cin + c0, ulong(cin));
          simdgroup_load(b[0], wBase + c0 * cout, ulong(cout));
          simdgroup_load(b[1], wBase + c0 * cout + 8, ulong(cout));
          simdgroup_multiply_accumulate(acc[0][0], a[0], b[0], acc[0][0]);
          simdgroup_multiply_accumulate(acc[0][1], a[0], b[1], acc[0][1]);
          simdgroup_multiply_accumulate(acc[1][0], a[1], b[0], acc[1][0]);
          simdgroup_multiply_accumulate(acc[1][1], a[1], b[1], acc[1][1]);
        }
      }
      threadgroup float* mine = scratch + sg * 256;   // [16 pixels][16 channels]
      simdgroup_store(acc[0][0], mine, 16);
      simdgroup_store(acc[0][1], mine + 8, 16);
      simdgroup_store(acc[1][0], mine + 8 * 16, 16);
      simdgroup_store(acc[1][1], mine + 8 * 16 + 8, 16);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint e = lane; e < 256; e += 32) {
        const int m = int(e) / 16, n = int(e) % 16;
        const int x = x0 + m;
        if (x >= width) { continue; }
        float value = mine[e] + float(bias[n0 + n]);
        if (flags & 1u) { value = clamp(value < 0.0f ? value * 0.01f : value, -6.0f, 6.0f); }
        const uint at = sampleOffset + uint((ty * width + x) * cout + n0 + n);
        if (flags & 2u) { value += float(residual[at]); }
        out[at] = value;
      }
      """#,
    header: "#include <metal_simdgroup_matrix>\n"
  )

  /// Dense `[Cout, Cin, 3, 3]` -> `[9*cinPadded][cout]` halves for the simdgroup kernel.
  static func packRows(_ weight: MLXArray, cinPadded: Int) -> MLXArray {
    let cout = weight.dim(0), cin = weight.dim(1)
    var w = weight.asType(.float32)
    if cinPadded > cin { w = padded(w, widths: [[0, 0], [0, cinPadded - cin], [0, 0], [0, 0]]) }
    // [cout, cin, 3, 3] -> [3, 3, cin, cout] -> [9*cin, cout]
    return contiguous(w.transposed(2, 3, 1, 0).reshaped([9 * cinPadded, cout])).asType(.float16)
  }

  /// Packs a dense `[Cout, Cin, 3, 3]` weight into the kernel layout `[tap][cin/4][cout][4]`
  /// (channels padded to `cinPadded`, a multiple of 4; `cout` a multiple of 8).
  static func pack(_ weight: MLXArray, cinPadded: Int) -> MLXArray {
    let cout = weight.dim(0), cin = weight.dim(1)
    precondition(cout % 8 == 0 && cinPadded % 4 == 0 && cinPadded >= cin)
    var w = weight.asType(.float32)
    if cinPadded > cin {
      w = padded(w, widths: [[0, 0], [0, cinPadded - cin], [0, 0], [0, 0]])
    }
    // [cout, cin, kh, kw] -> [kh*kw, cin/4, cout, 4]
    let packed = w.reshaped([cout, cinPadded / 4, 4, 9]).transposed(3, 1, 0, 2)
    return contiguous(packed).asType(.float16)
  }

  struct Layer {
    let packed: MLXArray   // [9, cin/4, cout, 4] fp16 (per-pixel kernel)
    let rows: MLXArray     // [9*cin, cout] fp16 (simdgroup kernel)
    let bias: MLXArray     // [cout] fp16
    let cin: Int
    let cout: Int

    init(weight: MLXArray, bias: MLXArray, cinPadded: Int? = nil) {
      let cin = cinPadded ?? ((weight.dim(1) + 7) / 8 * 8)
      self.packed = FrameGenerationFusedConv.pack(weight, cinPadded: cin)
      self.rows = FrameGenerationFusedConv.packRows(weight, cinPadded: cin)
      self.bias = bias.asType(.float16)
      self.cin = cin
      self.cout = weight.dim(0)
      eval(self.packed, self.rows, self.bias)
    }

    var simdgroupCapable: Bool { cout % 16 == 0 && cout <= 96 && cin % 8 == 0 }
  }

  /// `0` forces per-pixel convolution; `1` forces eligible SIMD layers.
  /// Unset selects by the layer's work size, including its batch dimension.
  nonisolated(unsafe) static var simdEnabled: Bool? = {
    switch ProcessInfo.processInfo.environment["MLXDLSS_FG_SIMD"] {
    case "0": false
    case "1": true
    default: nil
    }
  }()

  static func useSIMD(_ x: MLXArray, _ layer: Layer, pool: Bool) -> Bool {
    guard layer.simdgroupCapable else { return false }
    if let simdEnabled { return simdEnabled }
    // Pooled stems lose the one-launch epilogue on the SIMD path. Small
    // convolutions also cost less than the extra padding dispatch on M2 Max.
    return !pool && layer.cout >= 32 && x.dim(0) * x.dim(1) * x.dim(2) >= 16_384
  }

  /// The simdgroup-matrix convolution (no pooling; `cout % 16 == 0`, `cin % 8 == 0`).
  static func applySimd(_ x: MLXArray, _ layer: Layer, activation: Bool, residual: MLXArray? = nil) -> MLXArray {
    let (n, h, w) = (x.dim(0), x.dim(1), x.dim(2))
    precondition(x.dim(3) == layer.cin && layer.simdgroupCapable)
    // Matrix loads cover the whole 16-pixel tile, including its masked tail.
    let tail = (16 - w % 16) % 16
    let paddedInput = padded(x.asType(.float16), widths: [[0, 0], [1, 2], [1, 1 + tail], [0, 0]])
    var flags: UInt32 = activation ? 1 : 0
    if residual != nil { flags |= 2 }
    let params = MLXArray([UInt32(h), UInt32(w), UInt32(n)])
    let tiles = ((w + 15) / 16) * h * n
    let group = 32 * (layer.cout / 16)
    let res = residual ?? layer.bias
    return simdKernel(
      [contiguous(paddedInput), layer.rows, layer.bias, contiguous(res.asType(.float16)), params],
      template: [("inputChannels", layer.cin), ("outputChannels", layer.cout), ("epilogueFlags", Int(flags))],
      grid: (tiles * group, 1, 1),
      threadGroup: (group, 1, 1),
      outputShapes: [[n, h, w, layer.cout]],
      outputDTypes: [.float16]
    )[0]
  }

  /// `x` [N,H,W,cin] fp16 (cin == layer.cin) -> [N,H,W,cout] or [N,H/2,W/2,cout] with `pool`.
  static func apply(_ x: MLXArray, _ layer: Layer, activation: Bool, residual: MLXArray? = nil,
    pool: Bool = false, upsample: Bool = false, motionOnly: Bool = false
  ) -> MLXArray {
    precondition(!motionOnly || layer.cout == 8)
    precondition(x.dim(3) == layer.cin, "fused conv expects \(layer.cin) input channels, got \(x.dim(3))")
    let inputScale = upsample ? 2 : 1
    let (n, h, w) = (x.dim(0), x.dim(1) * inputScale, x.dim(2) * inputScale)
    if pool && (h < 2 || w < 2) {
      return MLXArray.zeros([n, h / 2, w / 2, layer.cout], dtype: .float16)
    }
    if !upsample && useSIMD(x, layer, pool: pool) {
      let y = applySimd(x, layer, activation: activation, residual: residual)
      return pool ? FrameGenerator.meanPool2(y[0..., 0..<(h / 2 * 2), 0..<(w / 2 * 2), 0...]) : y
    }
    let outH = pool ? h / 2 : h, outW = pool ? w / 2 : w
    var flags: UInt32 = activation ? 1 : 0
    if residual != nil { flags |= 2 }
    if pool { flags |= 4 }
    if motionOnly { flags |= 8 }
    let params = MLXArray([UInt32(h), UInt32(w), UInt32(outH), UInt32(outW), UInt32(n)])
    let count = n * outH * outW * (layer.cout / 8)
    let res = residual ?? layer.bias   // any array when unused; never read
    return kernel(
      [contiguous(x.asType(.float16)), layer.packed, layer.bias, contiguous(res.asType(.float16)), params],
      template: [("inputChannels", layer.cin), ("outputChannels", layer.cout), ("epilogueFlags", Int(flags)), ("inputScale", inputScale)],
      grid: (count, 1, 1),
      threadGroup: (min(count, 256), 1, 1),
      outputShapes: [[n, outH, outW, layer.cout]],
      outputDTypes: [.float16]
    )[0]
  }
}
