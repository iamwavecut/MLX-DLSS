// Adapted from Laurent00TT/dlss5-metal 8297bf8 (Apache-2.0).
// Modified for MLX-DLSS: explicit opt-in, stock MLX 0.33.1 and checked GPU probes.
import Foundation
import MLX

enum NeuralRenderingNativeE4M3 {
  static let enabled = ProcessInfo.processInfo.environment["MLXDLSS_NATIVE_E4M3"] == "1" && supported

  /// A compile-only check misses rounding differences. Exercise all half bit
  /// patterns on the actual device before selecting native conversions.
  static let supported: Bool = {
    guard #available(macOS 27, *) else { return false }
    let baseline = NeuralRenderingTransformerOperations.e4m3FastMetalHeaderText
      .replacingOccurrences(of: "mlxdlss_e4m3", with: "baseline_e4m3")
    let probe = MLXFast.metalKernel(name: "mlxdlss_native_e4m3_probe",
      inputNames: ["patterns"], outputNames: ["ok"], source: #"""
        uint i = thread_position_in_grid.x;
        half x = as_type<half>(ushort(patterns[i]));
        bool general = as_type<ushort>(half(float(mlxdlss_e4m3(x)))) ==
          as_type<ushort>(half(float(baseline_e4m3(x))));
        bool finite = isnan(x) || as_type<ushort>(mlxdlss_e4m3_no_nan(x)) ==
          as_type<ushort>(baseline_e4m3_no_nan(x));
        bool positive = i >= 0x5F00 || as_type<ushort>(mlxdlss_e4m3_nonnegative(x)) ==
          as_type<ushort>(baseline_e4m3_nonnegative(x));
        ok[i] = general && finite && positive;
        """#, header: metalHeader + "\n" + baseline)
    let output = probe([MLXArray(Array(UInt16.min...UInt16.max))], grid: (65536, 1, 1),
      threadGroup: (256, 1, 1), outputShapes: [[65536]], outputDTypes: [.uint8])[0]
    do { try checkedEval(output) }
    catch {
      FileHandle.standardError.write(Data("Native E4M3 probe failed: \(error)\n".utf8))
      return false
    }
    return output.asArray(UInt8.self).allSatisfy { $0 == 1 }
  }()

  static let metalHeader = #"""
    #include <metal_packed_numeric>
    // Four values to E4M3 and back with the GPU's FP8 conversion: round to
    // nearest even, saturating at 448.
    inline half4 mlxdlss_e4m3_x4(half4 value) {
      return unpack<half>(pack<metal_fp8_e4m3_format>(value));
    }
    inline half4 mlxdlss_e4m3_x4(float4 value) {
      return unpack<half>(pack<metal_fp8_e4m3_format>(value));
    }
    struct mlxdlss_e4m3 {
      // The conversion keeps a NaN; the bit-arithmetic form saturates it to
      // +448, so the general form does too. Every other half and float rounds
      // to the same value (`NativeE4M3Tests`).
      mlxdlss_e4m3(half value) { rounded = isnan(value) ? half(448.0) : mlxdlss_e4m3_x4(half4(value)).x; }
      mlxdlss_e4m3(float value) { rounded = isnan(value) ? half(448.0) : mlxdlss_e4m3_x4(float4(value)).x; }

      operator float() {
        return float(rounded);
      }

      half rounded;
    };
    inline half mlxdlss_e4m3_no_nan(half value) { return mlxdlss_e4m3_x4(half4(value)).x; }
    inline half mlxdlss_e4m3_nonnegative(half value) { return mlxdlss_e4m3_x4(half4(value)).x; }
    """#

  static let wordMetalHeader = metalHeader + #"""

    // Four values to their E4M3 codes (round to nearest even, saturating at
    // 448), as the four bytes of one word.
    inline uint dlss5_fp8_word(half4 value) {
      return as_type<uint>(uchar4(pack<metal_fp8_e4m3_format>(value).as_storage_type()));
    }
    // The same with a NaN becoming +448 (code 0x7E), like `mlxdlss_e4m3_general_x4`.
    inline uint dlss5_fp8_general_word(half4 value) {
      const uchar4 codes = uchar4(pack<metal_fp8_e4m3_format>(value).as_storage_type());
      return as_type<uint>(select(codes, uchar4(0x7E), isnan(value)));
    }
    inline half4 dlss5_fp8_unpack(uint word) {
      return unpack<half>(packed_metal_fp8_e4m3<4>(packed_uchar4(as_type<uchar4>(word))));
    }
    """#

  private static let decodeKernel = MLXFast.metalKernel(
    name: "dlss5_e4m3_decode",
    inputNames: ["codes"],
    outputNames: ["decoded"],
    source: #"""
      const uint i = thread_position_in_grid.x * 4;
      *(device half4*)(decoded + i) = dlss5_fp8_unpack(*(const device uint*)(codes + i));
      """#,
    header: wordMetalHeader)

  /// The values of E4M3 codes (`uint8`, a multiple of four of them) as halfs.
  static func decode(_ codes: MLXArray) -> MLXArray {
    precondition(codes.dtype == .uint8 && codes.size % 4 == 0)
    return decodeKernel(
      [codes], grid: (codes.size / 4, 1, 1), threadGroup: (256, 1, 1),
      outputShapes: [codes.shape], outputDTypes: [.float16])[0]
  }

  private static let pack = MLXFast.metalKernel(
    name: "mlxdlss_pack_e4m3_heads", inputNames: ["input"], outputNames: ["codes"],
    source: #"""
      uint i = thread_position_in_grid.x * 4;
      *(device uint*)(codes + i) = dlss5_fp8_general_word(*(const device half4*)(input + i));
      """#, header: wordMetalHeader)

  static func encode(_ heads: MLXArray) -> MLXArray {
    precondition(heads.dtype == .float16 && heads.size.isMultiple(of: 4))
    return pack([heads], grid: (heads.size / 4, 1, 1), threadGroup: (256, 1, 1),
      outputShapes: [heads.shape], outputDTypes: [.uint8])[0]
  }
}
