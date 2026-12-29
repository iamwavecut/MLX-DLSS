import Foundation
import MLX

/// GPU implementations of the SR K window operations. Keep half rounding
/// boundaries and the original reduction tree, including the 16-lane fold.
enum SRWindowOperations {
  private static let requested = ProcessInfo.processInfo.environment["MLXDLSS_SR_FUSED"] != "0"
  static var enabled: Bool { requested && Device.defaultDevice().deviceType == .gpu }

  private static let header = #"""
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    inline half sr_total(thread const half4* p) {
      const half4 a = p[0] + p[2];
      const half4 b = p[1] + p[3];
      const half2 c = (a.xy + a.zw) + (b.xy + b.zw);
      return c.x + c.y;
    }
    """#

  static func normalize(_ input: MLXArray, _ gamma: MLXArray) -> MLXArray {
    let c = input.dim(-1)
    return normKernel(
      [contiguous(input), gamma], template: [("channels", c)],
      grid: (input.size / c, 1, 1), threadGroup: (128, 1, 1),
      outputShapes: [input.shape], outputDTypes: [.float16])[0]
  }

  private static let normKernel = MLXFast.metalKernel(
    name: "mlxdlss_sr_norm",
    inputNames: ["input", "gamma"], outputNames: ["output"],
    source: #"""
      const uint start = thread_position_in_grid.x * (channels / 4);
      const device half4* row = (const device half4*)input + start;
      const device half4* g = (const device half4*)gamma;
      device half4* dest = (device half4*)output + start;
      half4 p[4];
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < 4; ++j) {
        p[j] = row[j] * row[j] + row[j + 4] * row[j + 4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 8; i < channels / 4; i += 8) {
          const half4 a = row[i+j], b = row[i+j+4];
          p[j] += a*a + b*b;
        }
      }
      const float s = float(sr_total(p));
      const half inv = s > 0.0f ? half(metal::precise::rsqrt(s)) : 0.0h;
      for (uint i = 0; i < channels / 4; ++i) { dest[i] = row[i] * (inv * g[i]); }
      """#, header: header)

  static func probabilities(_ scores: MLXArray) -> MLXArray {
    probabilityKernel(
      [contiguous(scores)], grid: (scores.size / 64, 1, 1), threadGroup: (128, 1, 1),
      outputShapes: [scores.shape], outputDTypes: [.float16])[0]
  }

  private static let probabilityKernel = MLXFast.metalKernel(
    name: "mlxdlss_sr_probabilities",
    inputNames: ["scores"], outputNames: ["output"],
    source: #"""
      const uint start = thread_position_in_grid.x * 16;
      const device half4* row = (const device half4*)scores + start;
      device half4* dest = (device half4*)output + start;
      half4 e[16], p[4];
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 16; ++i) {
        const half4 t = clamp(row[i], -21.640625h, 21.640625h);
        const half4 factor = half4(float4(t*t) * -0.0007119178771972656f + 1.0f);
        const half4 power = half4(float4(t) * float4(factor) - 5.05078125f);
        e[i] = half4(metal::pow(float4(2.0f), float4(power)));
      }
      for (uint j = 0; j < 4; ++j) { p[j] = (e[j]+e[j+4]) + (e[j+8]+e[j+12]); }
      const half inv = half(1.0f / float(sr_total(p)));
      for (uint i = 0; i < 16; ++i) { dest[i] = e[i] * inv; }
      """#, header: header)

  static func activation(_ input: MLXArray) -> MLXArray {
    activationKernel(
      [contiguous(input)], grid: (input.size / 4, 1, 1), threadGroup: (256, 1, 1),
      outputShapes: [input.shape], outputDTypes: [.float16])[0]
  }

  private static let activationKernel = MLXFast.metalKernel(
    name: "mlxdlss_sr_activation",
    inputNames: ["input"], outputNames: ["output"],
    source: #"""
      const uint i = thread_position_in_grid.x;
      const half4 v = ((const device half4*)input)[i];
      const float4 t = float4(clamp(v, -2.0h, 2.0h));
      const float a = float(half(as_type<float>(0x3ed306ebu)));
      const float b = float(half(as_type<float>(0x3da60dd6u)));
      const half4 slope = half4(a - b * abs(t));
      ((device half4*)output)[i] = v * half4(0.5f + t * float4(slope));
      """#, header: header)

  /// Generate reflected coordinates in the same dispatch as the NHWC gather.
  static func windows(_ image: MLXArray, _ s: DLSSSuperResolver.Spec, scale: Int) -> MLXArray {
    let side = 8 / scale
    let shape = [s.gridX * s.gridY, side * side, image.dim(-1)]
    let args = MLXArray(
      [
        s.width / scale, s.height / scale, s.gridX, s.offsetX / scale,
        s.offsetY / scale, image.dim(-1) / 4,
      ].map(UInt32.init))
    return windowKernel(
      [contiguous(image), args], template: [("side", side)],
      grid: (shape.reduce(1, *) / 4, 1, 1), threadGroup: (256, 1, 1),
      outputShapes: [shape], outputDTypes: [.float16])[0]
  }

  private static let windowKernel = MLXFast.metalKernel(
    name: "mlxdlss_sr_window_gather",
    inputNames: ["image", "args"], outputNames: ["output"],
    source: #"""
      const uint index = thread_position_in_grid.x;
      const uint c = args[5], token = index / c, win = token / (side * side);
      const int col = int((win % args[2]) * side + token % side);
      const int row = int((win / args[2]) * side + (token / side) % side);
      const int x = abs(col - int(args[3])), y = abs(row - int(args[4]));
      const uint sx = min(x, 2 * (int(args[0])-1) - x);
      const uint sy = min(y, 2 * (int(args[1])-1) - y);
      ((device half4*)output)[index] = ((const device half4*)image)[(sy*args[0]+sx)*c + index%c];
      """#)
}
