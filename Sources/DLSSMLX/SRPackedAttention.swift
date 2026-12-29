import Foundation
import MLX

/// Batch the heads of a 64-token SR window without changing the order of
/// half-precision additions. Fixed attention has only V. Dynamic attention
/// stores [V, Q, K] in 32-channel runs for each head.
struct SRPackedAttention {
  static let enabled = ProcessInfo.processInfo.environment["MLXDLSS_SR_PACKED"] != "0"

  private let heads: Int
  private let fixed: Bool
  private let input: MLXArray
  private let positions: MLXArray
  private let output: MLXArray

  static func hasFixedWeights(stage: Int) -> Bool {
    stage == 1 || stage == 2 || stage == 11
  }

  init(weights: [String: MLXArray], stage: Int, heads: Int) {
    self.heads = heads
    fixed = Self.hasFixedWeights(stage: stage)
    func w(_ key: String, _ head: Int) -> MLXArray { weights["\(stage).\(key)\(head)"]! }
    let names = fixed ? ["v"] : ["v", "q", "k"]
    input = concatenated((0..<heads).flatMap { h in names.map { w($0, h) } }, axis: 1)
    positions = stacked((0..<heads).map { w("position", $0) }, axis: 0)
    output = concatenated((0..<heads).map { w("projection", $0) }, axis: 0)
  }

  var tensors: [MLXArray] {
    [input, positions, output]
  }

  func callAsFunction(_ normalized: MLXArray, bias: MLXArray) -> MLXArray {
    let projected = SRProjection.apply(normalized, input, nil)
    let values = Self.attention(projected, positions: positions, heads: heads, fixed: fixed)
    // Each head contributes exactly four eight-wide products. SRProjection
    // starts from the original bias and rounds after each one, across heads.
    return SRProjection.apply(values, output, bias)
  }

  private static func attention(
    _ projected: MLXArray, positions: MLXArray, heads: Int, fixed: Bool
  ) -> MLXArray {
    let n = projected.dim(0)
    let args = MLXArray([UInt32(heads)])
    let p: MLXArray
    if fixed {
      p = positions
    } else {
      let scores = kernel(
        [projected, positions, args], template: [("scores", true), ("fixed", false)],
        grid: (heads * 4 * 32, 4, n), threadGroup: (32, 1, 1),
        outputShapes: [[n, heads, 64, 64]], outputDTypes: [.float16])[0]
      p = SRWindowOperations.probabilities(scores)
    }
    return kernel(
      [projected, p, args], template: [("scores", false), ("fixed", fixed)],
      grid: (heads * 2 * 32, 4, n), threadGroup: (32, 1, 1),
      outputShapes: [[n, 64, heads * 32]], outputDTypes: [.float16])[0]
  }

  // The score pass reads Q and transposed K directly from the packed rows.
  // The value pass writes adjacent 32-channel slices of one output matrix.
  private static let kernel = MLXFast.metalKernel(
    name: "mlxdlss_sr_attention_blocks", inputNames: ["qkv", "pos", "args"], outputNames: ["out"],
    source: #"""
      const uint heads = args[0], window = threadgroup_position_in_grid.z;
      const uint tx = threadgroup_position_in_grid.x, y = threadgroup_position_in_grid.y * 16;
      const uint head = tx / (scores ? 4 : 2), x = (tx % (scores ? 4 : 2)) * 16;
      const uint pitch = heads * (fixed ? 32 : 96);
      const uint block = window * heads + head;
      const device half* base = qkv + window * 64 * pitch + head * (fixed ? 32 : 96);
      const device half* weights = pos + (scores || fixed ? head : block) * 4096;
      simdgroup_half8x8 result[2][2];
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 2; ++i) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 2; ++j) {
          if (scores) {
            simdgroup_load(result[i][j], weights + (y + i * 8) * 64 + x + j * 8, 64);
          } else {
            result[i][j] = simdgroup_half8x8(0.0h);
          }
        }
      }
      for (uint k = 0; k < (scores ? 32 : 64); k += 8) {
        simdgroup_half8x8 a[2], b[2];
        if (scores) {
          simdgroup_load(a[0], base + y * pitch + 32 + k, pitch);
          simdgroup_load(a[1], base + (y + 8) * pitch + 32 + k, pitch);
          simdgroup_load(b[0], base + x * pitch + 64 + k, pitch, ulong2(0, 0), true);
          simdgroup_load(b[1], base + (x + 8) * pitch + 64 + k, pitch, ulong2(0, 0), true);
        } else {
          simdgroup_load(a[0], weights + y * 64 + k, 64);
          simdgroup_load(a[1], weights + (y + 8) * 64 + k, 64);
          simdgroup_load(b[0], base + k * pitch + x, pitch);
          simdgroup_load(b[1], base + k * pitch + x + 8, pitch);
        }
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 2; ++i) {
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 2; ++j) {
            simdgroup_float8x8 product = simdgroup_float8x8(0.0f);
            simdgroup_multiply_accumulate(product, a[i], b[j], product);
            _Pragma("clang loop unroll(full)")
            for (uint e = 0; e < 2; ++e) {
              result[i][j].thread_elements()[e] = half(product.thread_elements()[e] + float(result[i][j].thread_elements()[e]));
            }
          }
        }
      }
      const uint stride = scores ? 64 : heads * 32;
      device half* dest = out + (scores ? block * 4096 : window * 64 * stride + head * 32) + y * stride + x;
      simdgroup_store(result[0][0], dest, stride);
      simdgroup_store(result[0][1], dest + 8, stride);
      simdgroup_store(result[1][0], dest + 8 * stride, stride);
      simdgroup_store(result[1][1], dest + 8 * stride + 8, stride);
      """#, header: "#include <metal_simdgroup_matrix>\n")
}
