import Foundation
import MLX

/// SR projections round to half after adding each eight-wide dot product.
/// A single ordinary GEMM accumulates across those boundaries and can change
/// the reconstruction filter. Keep the rounded tile in registers instead.
enum SRProjection {
  static let enabled = ProcessInfo.processInfo.environment["MLXDLSS_SR_PROJECTION"] != "0"

  static func apply(_ x: MLXArray, _ w: MLXArray, _ bias: MLXArray?, activate: Bool = false) -> MLXArray {
    let n = max(x.ndim == 3 ? x.dim(0) : 1, w.ndim == 3 ? w.dim(0) : 1)
    let m = x.dim(-2)
    let k = x.dim(-1)
    let c = w.dim(-1)
    precondition(m % 16 == 0 && c % 16 == 0 && k % 8 == 0)
    let right = contiguous(w)
    let params = MLXArray(
      [
        m, k, c, x.ndim == 2 ? 0 : m * k, w.ndim == 2 ? 0 : k * c,
        bias?.ndim == 3 ? m * c : 0, (bias?.ndim ?? 0) > 1 ? c : 0, bias == nil ? 0 : 1,
      ].map(UInt32.init))
    return kernel(
      [contiguous(x), right, bias.map { contiguous($0) } ?? right, params],
      template: [("activate", activate)], grid: (c / 16 * 32, m / 16, n), threadGroup: (32, 1, 1),
      outputShapes: [[n, m, c]], outputDTypes: [.float16])[0]
  }

  private static let kernel = MLXFast.metalKernel(
    name: "mlxdlss_sr_projection", inputNames: ["lhs", "rhs", "bias", "params"],
    outputNames: ["output"],
    source: #"""
      const uint rows = params[0], inner = params[1], cols = params[2];
      const uint x = threadgroup_position_in_grid.x * 16;
      const uint y = threadgroup_position_in_grid.y * 16;
      const uint batch = threadgroup_position_in_grid.z;
      const device half* left = lhs + batch * params[3] + y * inner;
      const device half* right = rhs + batch * params[4] + x;
      simdgroup_half8x8 result[2][2];
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 2; ++i) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 2; ++j) {
          if (params[7]) {
            simdgroup_load(result[i][j], bias + batch * params[5] + (y + i * 8) * params[6] + x + j * 8, params[6]);
          } else {
            result[i][j] = simdgroup_half8x8(0.0h);
          }
        }
      }
      for (uint k = 0; k < inner; k += 8) {
        simdgroup_half8x8 a[2], b[2];
        simdgroup_load(a[0], left + k, inner);
        simdgroup_load(a[1], left + k + 8 * inner, inner);
        simdgroup_load(b[0], right + k * cols, cols);
        simdgroup_load(b[1], right + k * cols + 8, cols);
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
      // Preserve the half output of the last accumulation before the nonlinearity.
      if (activate) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 2; ++i) {
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 2; ++j) {
            _Pragma("clang loop unroll(full)")
            for (uint e = 0; e < 2; ++e) {
              result[i][j].thread_elements()[e] = sr_activate(result[i][j].thread_elements()[e]);
            }
          }
        }
      }
      device half* out = output + (batch * rows + y) * cols + x;
      simdgroup_store(result[0][0], out, cols);
      simdgroup_store(result[0][1], out + 8, cols);
      simdgroup_store(result[1][0], out + 8 * cols, cols);
      simdgroup_store(result[1][1], out + 8 * cols + 8, cols);
      """#, header: "#include <metal_simdgroup_matrix>\n" + SRWindowOperations.activationHeader)
}
