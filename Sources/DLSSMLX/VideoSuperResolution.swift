import Foundation
import MLX
import MLXNN

/// Experimental RTX Video Super Resolution: High Bitrate Low (mode 16), 2x.
/// Uses independently supplied logical weights from VSR 1.8.2. Each frame is
/// independent; input and output follow the vendor's 8-bit RGB quantization.
public final class VideoSuperResolver {
  public struct Error: Swift.Error, CustomStringConvertible, LocalizedError {
    public let description: String
    public var errorDescription: String? { description }
  }

  public static let modelIdentifier = "rtx-vsr-1.8.2-highbitrate-low-2x"

  /// Logical weight shapes are [output channels, input channels, height, width].
  public static let weightShapes: [String: [Int]] = {
    var shapes: [String: [Int]] = [:]
    func convolution(_ name: String, _ input: Int, _ output: Int, _ size: Int = 3) {
      shapes[name + ".weight"] = [output, input, size, size]
      shapes[name + ".bias"] = [output]
    }
    func block(_ name: String, _ input: Int, _ output: Int) {
      convolution(name + ".conv0", input, output)
      convolution(name + ".conv1", output, output)
      convolution(name + ".shortcut", input, output, 1)
    }
    for (index, channels) in [(16,16),(16,32),(32,32),(32,64),(64,64)].enumerated() {
      block("encoder\(index)", channels.0, channels.1)
    }
    for (index, channels) in [(64,64),(64,32),(32,32),(32,16)].enumerated() {
      convolution("decoder\(index).upsample", channels.0, channels.1)
      block("decoder\(index)", channels.1 * 2, channels.1)
    }
    convolution("output.conv", 16, 64)
    convolution("output.project", 64, 48, 1)
    return shapes
  }()

  private struct Layer {
    let weight: MLXArray
    let bias: MLXArray
    func callAsFunction(_ input: MLXArray) -> MLXArray {
      conv2d(input, weight, padding: IntOrPair(weight.dim(1) / 2)) + bias
    }
  }
  private let layers: [String: Layer]
  private let nearest = Upsample(scaleFactor: 2.0, mode: .nearest)
  private let cubic = Upsample(scaleFactor: 2.0, mode: .cubic())

  public convenience init(weightsURL: URL) throws {
    try self.init(weights: loadArrays(url: weightsURL, stream: .cpu))
  }

  public init(weights: [String: MLXArray]) throws {
    let expected = Set(Self.weightShapes.keys)
    guard Set(weights.keys) == expected else {
      let missing = expected.subtracting(weights.keys).sorted()
      let extra = Set(weights.keys).subtracting(expected).sorted()
      throw Error(description: "VSR weights: missing \(missing), unexpected \(extra)")
    }
    var prepared: [String: MLXArray] = [:]
    for (name, shape) in Self.weightShapes {
      let source = weights[name]!
      guard source.shape == shape, source.dtype == .float16 || source.dtype == .float32 else {
        throw Error(description: "\(name): expected floating-point weights of shape \(shape), got \(source.shape) \(source.dtype)")
      }
      let value = source.asType(.float16)
      guard isFinite(value).all().item(Bool.self) else {
        throw Error(description: "\(name): weights must be finite in float16")
      }
      prepared[name] = value
    }
    var layers: [String: Layer] = [:]
    for name in expected where name.hasSuffix(".weight") {
      let stem = String(name.dropLast(7))
      layers[stem] = Layer(weight: contiguous(prepared[name]!.transposed(0,2,3,1)), bias: prepared[stem + ".bias"]!)
    }
    self.layers = layers
  }

  private static let fusedELU = ProcessInfo.processInfo.environment["MLXDLSS_VSR_ELU"] != "0"
  private static let profile = ProcessInfo.processInfo.environment["MLXDLSS_VSR_PROFILE"] == "1"

  static func referenceELU(_ input: MLXArray) -> MLXArray {
    let value = input.asType(.float32)
    return MLX.which(value .>= 0, value, exp(value) - 1).asType(.float16)
  }

  private func activated(_ input: MLXArray, _ name: String) -> MLXArray {
    let layer = layers[name]!
    let convolution = conv2d(input, layer.weight, padding: IntOrPair(layer.weight.dim(1) / 2))
    if Self.fusedELU, Device.defaultDevice().deviceType == .gpu,
      convolution.size / 4 <= Int(UInt32.max) {
      return Self.biasELU(convolution, layer.bias)
    }
    return Self.referenceELU(convolution + layer.bias)
  }

  /// Keep the half addition before ELU. Match MLX's precise float exponential
  /// for small negative values where subtracting 1 magnifies the error.
  static func biasELU(_ input: MLXArray, _ bias: MLXArray) -> MLXArray {
    precondition(input.dim(-1) % 4 == 0 && bias.size == input.dim(-1))
    return eluKernel([contiguous(input), contiguous(bias)], template: [("channels", input.dim(-1))],
      grid: (input.size / 4, 1, 1), threadGroup: (256, 1, 1),
      outputShapes: [input.shape], outputDTypes: [.float16])[0]
  }

  private static let eluKernel = MLXFast.metalKernel(name: "mlxdlss_vsr_bias_elu",
    inputNames: ["input", "bias"], outputNames: ["output"], source: #"""
      const uint i = thread_position_in_grid.x;
      const half4 v = ((const device half4*)input)[i] + ((const device half4*)bias)[i % (channels / 4)];
      const half4 negative = half4(metal::precise::exp(float4(v)) - 1.0f);
      ((device half4*)output)[i] = select(negative, v, v >= 0.0h);
      """#)

  private func block(_ input: MLXArray, _ name: String) -> MLXArray {
    let first = activated(input, name + ".conv0")
    let second = activated(first, name + ".conv1")
    return second + layers[name + ".shortcut"]!(input)
  }

  /// Upscale [N,H,W,3] floating-point RGB in [0,1] to [N,2H,2W,3].
  /// Values are clamped and rounded to RGB8 before inference. Padding repeats
  /// border pixels to a multiple of 32 and is removed from the result.
  public func upscale(_ rgb: MLXArray) throws -> MLXArray {
    guard rgb.ndim == 4, rgb.dim(0) > 0, rgb.dim(1) > 0, rgb.dim(2) > 0, rgb.dim(3) == 3,
      rgb.dtype == .float16 || rgb.dtype == .float32
    else { throw Error(description: "VSR expects nonempty [N,H,W,3] floating-point RGB") }
    let n = rgb.dim(0), originalH = rgb.dim(1), originalW = rgb.dim(2)
    let h = (originalH + 31) / 32 * 32, w = (originalW + 31) / 32 * 32
    var start = ContinuousClock.now
    func measure(_ name: String, _ value: MLXArray) {
      guard Self.profile else { return }
      eval(value)
      let d = start.duration(to: .now).components
      let ms = Double(d.seconds) * 1000 + Double(d.attoseconds) / 1e15
      FileHandle.standardError.write(Data("VSR \(name) \(String(format: "%.3f", ms)) ms\n".utf8))
      start = .now
    }
    let quantized = round(clip(rgb.asType(.float32), min: 0, max: 1) * 255) / 255
    var base = ((quantized - 0.5) * 2).asType(.float16)
    if h > originalH {
      let edge = base[0..., (originalH-1)..<originalH, 0..., 0...]
      base = concatenated([base, broadcast(edge, to: [n,h-originalH,originalW,3])], axis: 1)
    }
    if w > originalW {
      let edge = base[0..., 0..., (originalW-1)..<originalW, 0...]
      base = concatenated([base, broadcast(edge, to: [n,h,w-originalW,3])], axis: 2)
    }
    let rgba = concatenated([base, zeros([n,h,w,1], dtype: .float16)], axis: 3)
    var x = rgba.reshaped(n,h/2,2,w/2,2,4).transposed(0,1,3,2,4,5).reshaped(n,h/2,w/2,16)
    measure("prepare", x)
    var skips: [MLXArray] = []
    for index in 0..<4 {
      x = block(x, "encoder\(index)")
      skips.append(x)
      x = x.asType(.float32).reshaped(n,x.dim(1)/2,2,x.dim(2)/2,2,x.dim(3))
        .mean(axes: [2,4]).asType(.float16)
      measure("encoder-\(index)", x)
    }
    x = block(x, "encoder4")
    measure("encoder-4", x)
    for index in 0..<4 {
      x = activated(nearest(x), "decoder\(index).upsample")
      x = block(concatenated([x, skips.removeLast()], axis: 3), "decoder\(index)")
      measure("decoder-\(index)", x)
    }
    x = layers["output.project"]!(activated(x, "output.conv"))
    // The bounded output head is significant on highlights and sharp edges.
    x = tanh(x.asType(.float32)).asType(.float16)
    measure("head", x)
    let output: MLXArray
    if Self.fusedOutputEnabled, x.size <= Int(UInt32.max), Device.defaultDevice().deviceType == .gpu {
      output = Self.compose(base, head: x, height: originalH, width: originalW)
    } else {
      output = referenceOutput(base, head: x, height: originalH, width: originalW)
    }
    measure("compose", output)
    return output
  }

  func referenceOutput(_ base: MLXArray, head x: MLXArray, height originalH: Int, width originalW: Int) -> MLXArray {
    let (n, h, w) = (base.dim(0), base.dim(1), base.dim(2))
    let residual = x.reshaped(n,h/2,w/2,3,4,4).transposed(0,1,4,2,5,3).reshaped(n,h*2,w*2,3)
    let image = cubic(base.asType(.float32))
    let output = clip((image + residual.asType(.float32)) * 0.5 + 0.5, min: 0, max: 1)
      .asType(.float16).asType(.float32)
    return (floor(output * 255) / 255)[0..., 0..<(originalH*2), 0..<(originalW*2), 0...]
  }

  private static let fusedOutputEnabled = ProcessInfo.processInfo.environment["MLXDLSS_VSR_FUSED_OUTPUT"] != "0"

  /// Combine all 16 cubic samples with the shuffled residual in registers.
  /// The output grid excludes padding, but the filters see the padded image.
  static func compose(_ base: MLXArray, head: MLXArray, height: Int, width: Int) -> MLXArray {
    let shape = [base.dim(0), height * 2, width * 2, 3]
    let params = MLXArray([UInt32(base.dim(1)), UInt32(base.dim(2)), UInt32(height * 2), UInt32(width * 2)])
    return composeKernel([contiguous(base), contiguous(head), params],
      grid: (width * 2, height * 2, base.dim(0)), threadGroup: (16, 8, 1),
      outputShapes: [shape], outputDTypes: [.float32])[0]
  }

  private static let composeKernel = MLXFast.metalKernel(
    name: "mlxdlss_vsr_output", inputNames: ["base", "head", "params"], outputNames: ["out"],
    source: #"""
      const uint x = thread_position_in_grid.x, y = thread_position_in_grid.y;
      const uint batch = thread_position_in_grid.z;
      const int h = int(params[0]), w = int(params[1]);
      const uint oh = params[2], ow = params[3];
      if (x >= ow || y >= oh) { return; }
      // Half-pixel grid at 2x. Keys cubic (a = -3/4) at 1/4 and 3/4,
      // in MLXNN's left, right, outer left, outer right order.
      constexpr int offsets[] = {0, 1, -1, 2};
      const float4 quarter = float4(225, 67, -27, -9) / 256.0f;
      const float4 wx = (x & 1) ? quarter : quarter.yxwz;
      const float4 wy = (y & 1) ? quarter : quarter.yxwz;
      const int ix = int(x / 2) - int((x & 1) == 0);
      const int iy = int(y / 2) - int((y & 1) == 0);
      const uint src = batch * h * w;
      float3 sum = 0;
      // MLXNN varies the first spatial index fastest. Preserve its reduction order.
      _Pragma("clang loop unroll(full)")
      for (int i = 0; i < 4; ++i) {
        const int col = clamp(ix + offsets[i], 0, w - 1);
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
          const int row = clamp(iy + offsets[j], 0, h - 1);
          const uint p = (src + row * w + col) * 3;
          sum += (wy[j] * wx[i]) * float3(base[p], base[p+1], base[p+2]);
        }
      }
      const uint start = ((batch * (h / 2) + y / 4) * (w / 2) + x / 4) * 48 + (y % 4) * 4 + x % 4;
      const float3 detail = float3(head[start], head[start + 16], head[start + 32]);
      const half3 rgb = half3(clamp((sum + detail) * 0.5f + 0.5f, 0.0f, 1.0f));
      const float3 quantized = floor(float3(rgb) * 255.0f) / 255.0f;
      const uint dest = ((batch * oh + y) * ow + x) * 3;
      out[dest] = quantized.x;
      out[dest+1] = quantized.y;
      out[dest+2] = quantized.z;
      """#, header: "#pragma clang fp contract(off)\n#pragma clang fp reassociate(off)\n")
}

/// Completes the lazy graph before passing a frame across actor boundaries.
public actor MLXNativeSuperResolver {
  private let model: VideoSuperResolver

  public init(weightsURL: URL) throws {
    model = try VideoSuperResolver(weightsURL: weightsURL)
  }

  public func upscale(_ frame: MLXVideoFrame) throws -> MLXVideoFrame {
    try MLXVideoFrame(model.upscale(frame.array))
  }
}
