// Adapted from Laurent00TT/dlss5-metal 8297bf8 (Apache-2.0).
// Modified for MLX-DLSS: explicit opt-in, stock MLX 0.33.1 and checked GPU probes.
import Foundation
import MLX

/// Two passes over K use the sequential half denominator and rounded
/// probabilities. No quadratic intermediate leaves threadgroup memory.
enum NeuralRenderingTensorGlobalAttention {
  static let enabled = ProcessInfo.processInfo.environment["MLXDLSS_TENSOR_GLOBAL"] == "1" && supported
  static let supported: Bool = {
    guard layoutIsSupported else { return false }
    let heads = MLXArray.zeros([1, 1, 66, 32], dtype: .float16)
    do {
      let result = apply(query: heads, key: heads, value: heads)
      try checkedEval(result)
      return result.asArray(Float.self).allSatisfy { $0 == 0 }
    } catch {
      FileHandle.standardError.write(Data("TensorOps attention probe failed: \(error)\n".utf8))
      return false
    }
  }()

  private static let declarations = #"""
      // Extents are (columns, rows).
      using Query8 = tensor<threadgroup metal_fp8_e4m3_format, extents<int, 32, 16>, tensor_inline>;
      using Keys8 = tensor<threadgroup metal_fp8_e4m3_format, extents<int, 32, 64>, tensor_inline>;
      using Weights = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>;
      constexpr auto scoreDescriptor = mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true);
      constexpr auto attendDescriptor = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 64, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
      mpp::tensor_ops::matmul2d<scoreDescriptor, execution_simdgroup> scoreOp;
      mpp::tensor_ops::matmul2d<attendDescriptor, execution_simdgroup> attendOp;

      """#

  /// The cooperative layout varies by GPU. Only assume capacity and valid coordinates.
  static let layoutIsSupported: Bool =
    NeuralRenderingNativeE4M3.supported
    && NeuralRenderingTensorSupport.hasValidLayout(
      name: "dlss5_tensor_global_attention_layout", declarations: declarations,
      results: [
        .init(expression: "scoreOp.get_destination_cooperative_tensor<Query8, Keys8, half>()", capacity: 32, rows: 16, columns: 64),
        .init(expression: "attendOp.get_destination_cooperative_tensor<Weights, Keys8, float>()", capacity: 16, rows: 16, columns: 32),
      ],
      header: NeuralRenderingNativeE4M3.wordMetalHeader)

  private static let weightsHeader = #"""

    // The recovered softmax weight of four capped scores: the vendor's
    // (packed << 5) + 0x7FF88000 on each half pair of the clamped affine
    // value, as 32-bit words.
    inline half4 dlss5_global_weights(half4 score) {
      half4 affine = fma(clamp(score, half4(-3.0h), half4(3.0h)), half4(0.044921875h), half4(1.30078125h));
      affine = clamp(affine, half4(1.03125h), half4(1.5693359375h));
      return as_type<half4>(uint2((as_type<uint2>(affine) << uint2(5u)) + uint2(0x7FF88000u)));
    }
    """#

  private static let kernel = MLXFast.metalKernel(
    name: "mlxdlss_tensor_global_attention",
    inputNames: ["codes", "params"], outputNames: ["output"], source: source,
    header: NeuralRenderingTensorSupport.header + NeuralRenderingNativeE4M3.wordMetalHeader + weightsHeader)

  static let source = #"""
      // Threadgroup memory: this threadgroup's queries as E4M3 codes (16 x 32
      // bytes per simdgroup), one tile of 64 keys and one of 64 values as
      // E4M3 codes (2 KB each), the weights or probabilities of a simdgroup's
      // rows for the current tile (16 x 64 halfs per simdgroup) and one
      // reciprocal per row.
      threadgroup uint4 queries4[simdgroups * 32];
      threadgroup uint4 keys4[128];
      threadgroup uint4 values4[128];
      threadgroup half4 weights4[simdgroups * 256];
      threadgroup half R[simdgroups * 16];
      const uint tokens = params[0];
      const uint heads = params[1];
      constexpr uint rowsPerThreadgroup = simdgroups * 16;
      const uint queryTiles = (tokens + rowsPerThreadgroup - 1) / rowsPerThreadgroup;
      const uint head = threadgroup_position_in_grid.x / queryTiles;
      const uint simd = simdgroup_index_in_threadgroup;
      const ushort lane = thread_index_in_simdgroup;
      const uint tid = simd * 32 + lane;
      const uint row0 = (threadgroup_position_in_grid.x % queryTiles) * rowsPerThreadgroup + simd * 16;
      const device uchar* queryCodes = (const device uchar*)codes + head * tokens * 32;
      const device uchar* keyCodes = (const device uchar*)codes + (heads + head) * tokens * 32;
      const device uchar* valueCodes = (const device uchar*)codes + (2 * heads + head) * tokens * 32;
      threadgroup uchar* Q = (threadgroup uchar*)queries4 + simd * 512;
      threadgroup half* W = (threadgroup half*)weights4 + simd * 1024;

  """# + declarations + NeuralRenderingTensorSupport.runMacros + #"""
      Query8 qTile(Q, extents<int, 32, 16>(), array<int, 2>{1, 32});
      Keys8 kTile((threadgroup uchar*)keys4, extents<int, 32, 64>(), array<int, 2>{1, 32});
      Keys8 vTile((threadgroup uchar*)values4, extents<int, 32, 64>(), array<int, 2>{1, 32});
      Weights wTile(W, extents<int, 64, 16>(), array<int, 2>{1, 64});

      // M2 and M5 can assign different rows to adjacent elements of one
      // lane. Query every element before packing independent conversions.
      uint4 scoreRow[8], scoreKey[8];
      {
        auto scores = scoreOp.get_destination_cooperative_tensor<Query8, Keys8, half>();
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 32; ++j) {
          const auto index = scores.get_multidimensional_index(j);
          scoreKey[j / 4][j % 4] = uint(index[0]);
          scoreRow[j / 4][j % 4] = uint(index[1]);
        }
      }

      // This simdgroup's queries (zeros past the last token).
      {
        const uint row = row0 + lane / 2;
        const uint offset = (lane % 2) * 16;
        *(threadgroup uint4*)(Q + (lane / 2) * 32 + offset) =
          row < tokens ? *(const device uint4*)(queryCodes + row * 32 + offset) : uint4(0u);
      }

      // Pass 1: every row's sequential half total of the weights, in key order.
      half total = 0.0h;
      for (uint key0 = 0; key0 < tokens; key0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 128; i += simdgroups * 32) {
          const uint key = key0 + i / 2;
          keys4[i] = key < tokens ? *(const device uint4*)(keyCodes + key * 32 + (i % 2) * 16) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto scores = scoreOp.get_destination_cooperative_tensor<Query8, Keys8, half>();
        scoreOp.run(qTile, kTile, scores);
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 8; ++j) { SET_RUN(scores, j, dlss5_global_weights(RUN(scores, j))); }
        scores.store(wTile);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16) {
          if (key0 + 64 <= tokens) {
            const threadgroup half4* row4 = (const threadgroup half4*)(W + lane * 64);
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 16; ++i) {
              const half4 w = row4[i];
              total += w.x;
              total += w.y;
              total += w.z;
              total += w.w;
            }
          } else {
            const threadgroup half* row = W + lane * 64;
            for (uint i = 0; i < tokens - key0; ++i) { total += row[i]; }
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (lane < 16) { R[simd * 16 + lane] = half(1.0f / float(total)); }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      half4 reciprocal[8];
      _Pragma("clang loop unroll(full)")
      for (ushort j = 0; j < 32; ++j) {
        reciprocal[j / 4][j % 4] = R[simd * 16 + scoreRow[j / 4][j % 4]];
      }

      // Pass 2: E4M3 probabilities (non-negative, at most about 1: no NaN,
      // nothing to saturate; zero for keys past the last token) and their
      // products with the values, accumulated in float over all keys.
      auto attended = attendOp.get_destination_cooperative_tensor<Weights, Keys8, float>();
      _Pragma("clang loop unroll(full)")
      for (ushort i = 0; i < 16; ++i) { attended[i] = 0.0f; }
      for (uint key0 = 0; key0 < tokens; key0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 128; i += simdgroups * 32) {
          const uint key = key0 + i / 2;
          const uint offset = (i % 2) * 16;
          const bool inside = key < tokens;
          keys4[i] = inside ? *(const device uint4*)(keyCodes + key * 32 + offset) : uint4(0u);
          values4[i] = inside ? *(const device uint4*)(valueCodes + key * 32 + offset) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto scores = scoreOp.get_destination_cooperative_tensor<Query8, Keys8, half>();
        scoreOp.run(qTile, kTile, scores);
        const bool partial = key0 + 64 > tokens;
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < 8; ++j) {
          half4 p = mlxdlss_e4m3_x4(dlss5_global_weights(RUN(scores, j)) * reciprocal[j]);
          if (partial) {
            p = select(p, half4(0.0h), uint4(key0) + scoreKey[j] >= uint4(tokens));
          }
          SET_RUN(scores, j, p);
        }
        scores.store(wTile);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        attendOp.run(wTile, vTile, attended);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }

      // E4M3(P * V) as codes, token-major: [token][head * 32 + channel].
      _Pragma("clang loop unroll(full)")
      for (ushort j = 0; j < 4; ++j) {
        const uchar4 bytes = as_type<uchar4>(dlss5_fp8_general_word(half4(float4(
          attended[j * 4], attended[j * 4 + 1], attended[j * 4 + 2], attended[j * 4 + 3]))));
        _Pragma("clang loop unroll(full)")
        for (ushort c = 0; c < 4; ++c) {
          const auto index = attended.get_multidimensional_index(ushort(j * 4 + c));
          const uint row = row0 + uint(index[1]);
          if (row < tokens) output[row * heads * 32 + head * 32 + uint(index[0])] = bytes[c];
        }
      }
      """#

  static func apply(query: MLXArray, key: MLXArray, value: MLXArray) -> MLXArray {
    // The existing cosine and value publishers already rounded all three planes.
    let codes = NeuralRenderingNativeE4M3.encode(concatenated([query, key, value], axis: 0))
    let heads = query.dim(1), tokens = query.dim(2), simdgroups = 4
    let queryTiles = (tokens + simdgroups * 16 - 1) / (simdgroups * 16)
    let result = kernel(
      [codes, MLXArray([UInt32(tokens), UInt32(heads)])],
      template: [("simdgroups", simdgroups)],
      grid: (heads * queryTiles * simdgroups * 32, 1, 1),
      threadGroup: (simdgroups * 32, 1, 1),
      outputShapes: [[1, tokens, heads * 32]], outputDTypes: [.uint8])[0]
    return NeuralRenderingNativeE4M3.decode(result)
  }
}
