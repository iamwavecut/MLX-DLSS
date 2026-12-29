// Adapted from Laurent00TT/dlss5-metal 8297bf8 (Apache-2.0).
// Modified for MLX-DLSS: explicit opt-in, stock MLX 0.33.1 and checked GPU probes.
import Foundation
import MLX

enum NeuralRenderingTensorSupport {
  static let header =
    "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"

  /// A thread's elements of a result four at a time (`hasValidLayout`).
  static let runMacros = #"""
    #define RUN(t, j) half4(t[(j) * 4], t[(j) * 4 + 1], t[(j) * 4 + 2], t[(j) * 4 + 3])
    #define SET_RUN(t, j, v) { const half4 run_ = (v); t[(j) * 4] = run_.x; t[(j) * 4 + 1] = run_.y; t[(j) * 4 + 2] = run_.z; t[(j) * 4 + 3] = run_.w; }

    """#

  /// One cooperative result tensor to check: the expression that makes it,
  /// how many elements a thread holds, and its extents.
  struct Result {
    let expression: String
    let capacity: Int
    let rows: Int
    let columns: Int
  }

  static func hasValidLayout(
    name: String, declarations: String, results: [Result], template: [(String, Int)] = [], header extra: String = ""
  ) -> Bool {
    guard !results.isEmpty else { return false }
    var source = declarations + "\nbool ok = true;\n"
    for (index, result) in results.enumerated() {
      source += """
        auto t\(index) = \(result.expression);
        ok = ok && t\(index).get_capacity() == \(result.capacity);
        for (ushort i = 0; ok && i < \(result.capacity); ++i) {
          const auto index = t\(index).get_multidimensional_index(i);
          ok = t\(index).is_valid_element(i)
            && index[0] >= 0 && index[0] < \(result.columns) && index[1] >= 0 && index[1] < \(result.rows);
        }

        """
    }
    source += "output[thread_position_in_grid.x] = ok ? 1.0f : 0.0f;\n"
    let probe = MLXFast.metalKernel(
      name: name, inputNames: ["seed"], outputNames: ["output"], source: source, header: header + extra)
    let result = probe(
      [MLXArray([Float(0)])], template: template, grid: (32, 1, 1), threadGroup: (32, 1, 1),
      outputShapes: [[32]], outputDTypes: [.float32])[0]
    do { try checkedEval(result) } catch {
      FileHandle.standardError.write(Data("TensorOps layout probe failed: \(error)\n".utf8))
      return false
    }
    return result.asArray(Float.self).allSatisfy { $0 == 1 }
  }
}
