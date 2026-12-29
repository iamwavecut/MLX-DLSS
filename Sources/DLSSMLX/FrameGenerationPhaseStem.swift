import Foundation
import MLX

/// First convolution of a single frame pair at two or three different phases.
/// Only input channel 9 changes. Share the first two float4 dots at each tap,
/// keeping the accumulation order of the ordinary pooled convolution.
enum FrameGenerationPhaseStem {
  typealias Layer = FrameGenerationFusedConv.Layer
  private static let kernel = MLXFast.metalKernel(
    name: "mlxdlss_fg_phase_stem",
    inputNames: ["input", "weights", "bias", "params"],
    outputNames: ["output"],
    source: #"""
      const int i = thread_position_in_grid.x;
      const int w = int(params[0]), h = int(params[1]);
      const int group = i % (32 / lanes), pixel = i / (32 / lanes);
      const int ox = pixel % (w / 2), oy = pixel / (w / 2);
      if (oy >= h / 2) return;
      const device half4* p = (const device half4*)input;
      const device half4* weight = (const device half4*)weights;
      float sum[batch][lanes] = {};
      for (int sy = 0; sy < 2; ++sy) {
        for (int sx = 0; sx < 2; ++sx) {
          float part[batch][lanes] = {};
          for (int tap = 0; tap < 9; ++tap) {
            const int y = oy * 2 + sy + tap / 3 - 1;
            const int x = ox * 2 + sx + tap % 3 - 1;
            if (y < 0 || y >= h || x < 0 || x >= w) continue;
            const int off = (y * w + x) * 4;
            const float4 a = float4(p[off]), b = float4(p[off + 1]);
            for (int c = 0; c < lanes; ++c) {
              // Packed weights: [tap][4 input groups][32 output channels].
              const device half4* k = weight + tap * 128 + group * lanes + c;
              const float va = dot(a, float4(k[0])), vb = dot(b, float4(k[32]));
              const float phaseWeight = float(k[64].y);
              for (int j = 0; j < batch; ++j) {
                part[j][c] += va;
                part[j][c] += vb;
                part[j][c] += phaseWeight * float(p[j * w * h * 4 + 2].y);
              }
            }
          }
          for (int j = 0; j < batch; ++j) {
            for (int c = 0; c < lanes; ++c) {
              const float z = part[j][c] + float(bias[group * lanes + c]);
              sum[j][c] += clamp(z < 0.f ? z * .01f : z, -6.f, 6.f);
            }
          }
        }
      }
      for (int j = 0; j < batch; ++j) {
        for (int c = 0; c < lanes; ++c) {
          output[(j * (w / 2) * (h / 2) + pixel) * 32 + group * lanes + c] = half(sum[j][c] * .25f);
        }
      }
      """#)

  static func apply(_ x: MLXArray, _ layer: Layer, lanes: Int) -> MLXArray {
    let n = x.dim(0), h = x.dim(1), w = x.dim(2)
    precondition((2...3).contains(n) && layer.cin == 16 && layer.cout == 32)
    precondition([2, 4, 8].contains(lanes) && x.dim(3) == 16 && h % 2 == 0 && w % 2 == 0)
    return kernel(
      [contiguous(x), layer.packed, layer.bias, MLXArray([UInt32(w), UInt32(h)])],
      template: [("batch", n), ("lanes", lanes)],
      grid: (w * h * 8 / lanes, 1, 1), threadGroup: (256, 1, 1),
      outputShapes: [[n, h / 2, w / 2, 32]], outputDTypes: [.float16])[0]
  }

  /// Bound calibration cost independently of the source size. Only layouts
  /// matching the original half bits can be selected. Zero means no sharing.
  static func select(batch: Int, layer: Layer, profile: MLXGPUProfile?,
                     defaults: UserDefaults = .standard) -> Int {
    let suggested = batch == 2 ? 8 : 4
    guard let profile else { return suggested }
    let key = "MLXDLSS.phaseStem.v1.\(profile.deviceName).\(profile.architecture)." +
      "\(ProcessInfo.processInfo.operatingSystemVersionString).\(batch)"
    let choices = [0, 2, 4, 8]
    if let cached = defaults.object(forKey: key) as? Int, choices.contains(cached) {
      return cached
    }
    let shape = [1, 480, 864, 3]
    let pixels = (MLXArray(0..<(480 * 864 * 3)) % 251).asType(.float32).reshaped(shape) / 250
    let phases = MLXArray((1...batch).map { Float($0) / Float(batch + 1) })
    let x = FrameGenerator.block0Input(pixels, 1 - pixels, phases: phases)
    eval(x)
    func run(_ lanes: Int) -> MLXArray {
      if lanes == 0 { return FrameGenerationFusedConv.apply(x, layer, activation: true, pool: true) }
      return apply(x, layer, lanes: lanes)
    }
    let reference = run(0).view(dtype: .uint16)
    eval(reference)
    let eligible = choices.filter { lanes in
      lanes == 0 || (run(lanes).view(dtype: .uint16) .== reference).all().item(Bool.self)
    }
    var samples = [Int: [Duration]]()
    for round in 0..<7 {
      for lanes in round.isMultiple(of: 2) ? eligible : Array(eligible.reversed()) {
        let start = ContinuousClock.now
        eval(run(lanes))
        samples[lanes, default: []].append(start.duration(to: .now))
      }
    }
    let winner = eligible.min { samples[$0]!.sorted()[3] < samples[$1]!.sorted()[3] } ?? 0
    defaults.set(winner, forKey: key)
    return winner
  }
}
