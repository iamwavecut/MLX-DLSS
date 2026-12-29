import MLX

/// One evaluated FG result shared between temporal SR and interpolation. The
/// first and last phases are closest to the endpoints. With 2x they coincide.
package final class FramePairPrediction: @unchecked Sendable {
  private let previous: MLXVideoFrame
  private let current: MLXVideoFrame
  private let prediction: MLXArray

  init(previous: MLXVideoFrame, current: MLXVideoFrame, prediction: MLXArray) {
    precondition(prediction.ndim == 4 && prediction.dim(3) == 8 && prediction.dim(0) > 0)
    self.previous = previous
    self.current = current
    self.prediction = contiguous(prediction)
    eval(self.prediction)
  }

  package func compose(previous a: MLXVideoFrame, current b: MLXVideoFrame) throws -> [MLXVideoFrame] {
    try Self.compose(prediction, source: current, previous: a, current: b)
  }

  static func compose(_ prediction: MLXArray, source: MLXVideoFrame,
    previous a: MLXVideoFrame, current b: MLXVideoFrame
  ) throws -> [MLXVideoFrame] {
    guard a.width == source.width * 2, a.height == source.height * 2,
      b.width == a.width, b.height == a.height else {
      throw MLXMediaError("Expected 2x originals matching the prediction")
    }
    // Warp one phase at a time to avoid materializing batches of high-resolution sources.
    return (0..<prediction.dim(0)).map { i in
      MLXVideoFrame(FrameGenerator.compose(a.array, b.array,
        coarse: prediction[i..<(i + 1)], scale: 4, sigmoidMask: true))
    }
  }

  package func motion(sceneCutThreshold: Float) -> MLXVideoMotion {
    let w = current.width, h = current.height
    let shape = MLXArray([w, h, prediction.dim(2), prediction.dim(1), prediction.dim(0)].map(UInt32.init))
    let flow = Self.endpointFlow([prediction, shape],
      grid: (2 * w * h, 1, 1), threadGroup: (128, 1, 1),
      outputShapes: [[2, h, w, 2]], outputDTypes: [.float32])[0]
    return MLXVideoMotion(current: current, previous: previous, rawVectors: flow[0..<1], reverse: flow[1..<2],
      sceneCutThreshold: sceneCutThreshold, rejectUnreliable: true)
  }

  // FG predicts two displacements from an intermediate pixel, measured in
  // half-resolution pixels. Invert the nearer displacement with three fixed
  // point iterations, then subtract it from the other to get the endpoint UV.
  private static let endpointFlow = MLXFast.metalKernel(
    name: "mlxdlss_fg_endpoint_flow", inputNames: ["p", "dim"], outputNames: ["dst"],
    source: #"""
      const uint i = thread_position_in_grid.x;
      const uint w = dim[0], h = dim[1], cw = dim[2], ch = dim[3];
      const bool backward = i < w * h;
      const uint phase = backward ? dim[4] - 1 : 0;
      const float2 pos = float2(i % w, (i / w) % h);
      float2 u = pos;
      float4 flow = 0;
      for (int k = 0; k < 3; ++k) {
        const float2 q = clamp(u * .5f, float2(0), float2(cw - 1, ch - 1));
        const uint2 z = uint2(q);
        const float2 t = q - float2(z);
        auto sample = [&](uint x, uint y) {
          const uint j = (phase * cw * ch + min(ch - 1, y) * cw + min(cw - 1, x)) * 8;
          return float4(p[j], p[j+1], p[j+2], p[j+3]);
        };
        flow = 2.f * mix(mix(sample(z.x, z.y), sample(z.x+1, z.y), t.x),
                         mix(sample(z.x, z.y+1), sample(z.x+1, z.y+1), t.x), t.y);
        if (!all(isfinite(flow))) break;
        u = pos - (backward ? flow.zw : flow.xy);
      }
      const float2 uv = (backward ? flow.xy - flow.zw : flow.zw - flow.xy) / float2(w, h);
      dst[i * 2] = uv.x;
      dst[i * 2 + 1] = uv.y;
      """#)
}
