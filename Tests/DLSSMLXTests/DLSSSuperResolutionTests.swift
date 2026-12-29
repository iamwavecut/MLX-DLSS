import Foundation
import MLX
import XCTest

@testable import DLSSMLX

final class DLSSSuperResolutionTests: XCTestCase {
  func testProjectionActivationUsesTheRoundedHalfResult() {
    MLXRandom.seed(871)
    for k in Set(DLSSSuperResolver.channels).sorted() {
      let x = MLXRandom.normal([3, 64, k]).asType(.float16)
      let w = MLXRandom.uniform(-0.2..<0.2, [k, 4 * k]).asType(.float16)
      let b = MLXRandom.normal([4 * k]).asType(.float16)
      let expected = DLSSSuperResolver.referenceActivation(SRProjection.apply(x, w, b))
      let actual = SRProjection.apply(x, w, b, activate: true)
      XCTAssertEqual((actual.view(dtype: .uint16) .!= expected.view(dtype: .uint16)).sum().item(Int.self), 0)
    }
  }

  func testTileTransfersReflectAgainstTheCroppedSource() {
    // Give padding independent values. Copying matching windows unchanged
    // would leak the out-of-bounds output of a previous attention block.
    MLXRandom.seed(216)
    for phase in 0..<8 {
      let specs = DLSSSuperResolver.specifications(width: 288, height: 256, frame: phase)
      for i in 1..<specs.count {
        let target = specs[i]
        for skip in target.stage >= 7 ? [false, true] : [false] {
          let source = skip ? target : specs[i - 1]
          let scale = source.stage <= 5 ? 2 : 1
          let targetScale = !skip && target.stage >= 7 ? 2 : 1
          let side = 8 / scale
          let tiles = MLXRandom.normal([source.gridY * source.gridX, side * side, 8]).asType(.float16)
          let padded = tiles.reshaped(source.gridY, source.gridX, side, side, 8)
            .transposed(0, 2, 1, 3, 4).reshaped(source.gridY * side, source.gridX * side, 8)
          let x = source.offsetX / scale, y = source.offsetY / scale
          let image = padded[y..<(y + source.height / scale), x..<(x + source.width / scale), 0...]
          let expected = DLSSSuperResolver.referenceWindows(image, target, scale: targetScale)
          let actual = SRWindowOperations.rewindow(tiles, from: source, scale: scale,
            to: target, targetScale: targetScale)
          XCTAssertEqual(actual.shape, expected.shape)
          XCTAssertEqual((actual.view(dtype: .uint16) .!= expected.view(dtype: .uint16)).sum().item(Int.self), 0,
            "phase \(phase), stage \(target.stage), skip \(skip)")
        }
      }
    }
  }

  func testRoundedProjectionWithBatchedMatricesAndBiases() {
    MLXRandom.seed(77)
    for (m,k,c) in [(16,640,160), (64,16,32), (64,32,48), (64,64,32), (64,160,640)] {
      let x = MLXRandom.normal([3,k,m]).asType(.float16).transposed(0,2,1)
      let w = MLXRandom.normal([3,c,k]).asType(.float16).transposed(0,2,1)
      let b = MLXRandom.normal([3,m,c]).asType(.float16)
      let cases: [(MLXArray,MLXArray,MLXArray?)] = [
        (x,w[0],nil), (x,w[0],b[0,0]), (x,w,b[0]), (x,w[0],b), (x[0],w,nil),
      ]
      for (a, weight, bias) in cases {
        let ref = DLSSSuperResolver.referenceProjection(a.ndim == 2 ? broadcast(a, to: x.shape) : a, weight, bias)
        let actual = SRProjection.apply(a, weight, bias)
        XCTAssertEqual(ref.shape, actual.shape)
        let differing = (ref.view(dtype: .uint16) .!= actual.view(dtype: .uint16)).sum().item(Int32.self)
        XCTAssertEqual(differing, 0, "x=\(a.shape), w=\(weight.shape), bias=\(bias?.shape ?? [])")
      }
    }
  }

  func testPackedAttentionPreservesEachRoundedHeadContribution() {
    MLXRandom.seed(541)
    for windows in [1, 3, 17] {
      checkPackedAttention(windows: windows)
    }
  }

  private func checkPackedAttention(windows: Int) {
    for (index, channels) in DLSSSuperResolver.channels.enumerated() {
      let stage = index + 1
      let heads = DLSSSuperResolver.heads[index]
      let fixed = [1, 2, 11].contains(stage)
      func tensor(_ shape: [Int]) -> MLXArray {
        MLXRandom.uniform(-0.25..<0.25, shape).asType(.float16)
      }
      var weights = [String: MLXArray]()
      let x = tensor([windows, 64, channels])
      let bias = tensor(stage == 1 || stage == 11 ? x.shape : [channels])
      var expected = bias
      for head in 0..<heads {
        func weight(_ name: String, _ shape: [Int]) -> MLXArray {
          let value = tensor(shape)
          weights["\(stage).\(name)\(head)"] = value
          return value
        }
        let v = SRProjection.apply(x, weight("v", [channels, 32]), nil)
        var p = weight("position", [64, 64])
        if !fixed {
          let q = SRProjection.apply(x, weight("q", [channels, 32]), nil)
          let k = SRProjection.apply(x, weight("k", [channels, 32]), nil)
          p = SRWindowOperations.probabilities(SRProjection.apply(q, k.transposed(0, 2, 1), p))
        }
        let value = SRProjection.apply(p, v, nil)
        expected = SRProjection.apply(value, weight("projection", [32, channels]), expected)
      }
      let packed = SRPackedAttention(weights: weights, stage: stage, heads: heads)
      let actual = packed(x, bias: bias)
      XCTAssertEqual(actual.shape, expected.shape)
      let mismatch = (actual.view(dtype: .uint16) .!= expected.view(dtype: .uint16)).sum()
      XCTAssertEqual(mismatch.item(Int32.self), 0, "stage \(stage), windows \(windows)")
    }
  }

  func testFusedSRRowOperationsPreserveHalfRounding() {
    func match(_ actual: MLXArray, _ expected: MLXArray, _ op: String) {
      XCTAssertEqual(actual.shape, expected.shape)
      XCTAssertEqual((actual.view(dtype: .uint16) .!= expected.view(dtype: .uint16)).sum().item(Int32.self), 0, op)
    }
    MLXRandom.seed(340)
    for c in Set(DLSSSuperResolver.channels).sorted() {
      let x = MLXRandom.normal([5,c,64]).asType(.float16).transposed(0,2,1)
      let g = MLXRandom.normal([c]).asType(.float16)
      for v in [x, x * 0, x * 100] {
        match(SRWindowOperations.normalize(v, g), DLSSSuperResolver.referenceNormalized(v, g), "norm \(c)")
      }
      match(SRWindowOperations.activation(x), DLSSSuperResolver.referenceActivation(x), "activation \(c)")
    }
    let scores = (MLXRandom.normal([37,64,64]) * 12).asType(.float16)
    match(SRWindowOperations.probabilities(scores), DLSSSuperResolver.referenceProbabilities(scores), "probabilities")
  }

  func testFusedSRWindowReflectionAcrossPhases() {
    for frame in 0..<8 {
      for s in DLSSSuperResolver.specifications(width: 288, height: 256, frame: frame) {
        for scale in s.stage >= 7 ? [1,2] : [1] {
          let input = MLXRandom.normal([s.width/scale,s.height/scale,8]).asType(.float16).transposed(1,0,2)
          let a = SRWindowOperations.windows(input, s, scale: scale)
          let b = DLSSSuperResolver.referenceWindows(input, s, scale: scale)
          XCTAssertEqual((a .!= b).sum().item(Int32.self), 0, "frame \(frame) stage \(s.stage) scale \(scale)")
        }
      }
    }
  }

  func testExternalSRMatchesReferenceBeforeEncoding() throws {
    guard let path = ProcessInfo.processInfo.environment["MLXDLSS_SR_MODEL"] else {
      throw XCTSkip("Set MLXDLSS_SR_MODEL for the eight-phase SR comparison")
    }
    let package = URL(fileURLWithPath: path)
    let reference = try DLSSSuperResolver(packageURL: package, optimized: false)
    let candidate = try DLSSSuperResolver(packageURL: package)
    MLXRandom.seed(312)
    for frame in 0...8 {
      let rgb = MLXRandom.uniform(0..<1, [1, 257, 533, 3])
      let motion = MLXRandom.uniform(-3..<3, [1, 257, 533, 2])
      let a = try reference.upscale(rgb, motion: motion, reset: frame == 8)
      let b = try candidate.upscale(rgb, motion: motion, reset: frame == 8)
      XCTAssertTrue(isFinite(b).all().item(Bool.self))
      XCTAssertEqual((a.view(dtype: .uint32) .!= b.view(dtype: .uint32)).sum().item(Int32.self), 0, "frame \(frame)")
    }
  }

  func testHalfHistoryHeaderKeepsCurrentFrameInFloat() {
    let pointers = "const device float* previousColor, const device float* previousLuma, const device float* color"
    let header = DLSSSuperResolver.halfHistoryHeader(pointers)
    XCTAssertEqual(header, "const device half* previousColor, const device half* previousLuma, const device float* color")
    for name in ["pointRead", "linearRead", "gatherRead"] {
      XCTAssertEqual(DLSSSuperResolver.halfHistoryHeader("float4 \(name)(const device float* t,"),
        "template <typename T> float4 \(name)(const device T* t,")
    }
  }

  func testReconstructionSpecializesOnlyFixedResourceBindings() {
    func load(_ offset: Int) -> String {
      "ulong(*((const device ulong*)(params+((rd7+(\(offset)))+0)-65536ul)))"
    }
    let offsets = [160, 184, 192, 200, 208, 248, 256, 272, 304]
    let input = offsets.map(load).joined(separator: ",")
    XCTAssertEqual(DLSSSuperResolver.specializeBindings(input), "1ul,2ul,3ul,4ul,5ul,7ul,8ul,6ul,9ul")
    for offset in [232, 240, 280] {
      XCTAssertEqual(DLSSSuperResolver.specializeBindings(load(offset)), load(offset))
    }
  }

  func testGeometryAndWindowCycle() {
    XCTAssertEqual(
      DLSSSuperResolver.geometry(width: 97, height: 65), [97, 65, 194, 130, 256, 256, 208, 144])
    XCTAssertEqual(
      DLSSSuperResolver.geometry(width: 1920, height: 1080),
      [1920, 1080, 3840, 2160, 960, 544, 3840, 2160])
    let expected = [(0, 2), (5, 6), (4, 0), (1, 4), (7, 5), (2, 1), (3, 7), (6, 3)]
    for frame in 0..<128 {
      let specs = DLSSSuperResolver.specifications(width: 960, height: 544, frame: frame)
      XCTAssertEqual(specs.count, 11)
      XCTAssertEqual(specs[5].offsetX, expected[frame % 8].0)
      XCTAssertEqual(specs[5].offsetY, expected[frame % 8].1)
      XCTAssertEqual(specs[0].offsetX, 4)
      XCTAssertEqual(specs[0].offsetY, 4)
      for index in 0..<5 {
        XCTAssertEqual(specs[index].offsetX, specs[10 - index].offsetX)
        XCTAssertEqual(specs[index].offsetY, specs[10 - index].offsetY)
      }
    }
  }

  func testRejectsUnsupportedPackageBeforeLoadingShader() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: directory) }
    let manifest = [
      "format": "mlxdlss-sr-v1", "model": "unsupported", "postprocessSHA256": "invalid",
    ]
    try JSONSerialization.data(withJSONObject: manifest).write(
      to: directory.appendingPathComponent("manifest.json"))
    XCTAssertThrowsError(try DLSSSuperResolver(packageURL: directory)) { error in
      XCTAssertTrue(error.localizedDescription.contains("Unsupported DLSS SR package"))
    }
  }

  /// Original library outputs and weights are supplied locally and never committed.
  func testOriginalSequenceAndResetWhenConfigured() throws {
    struct Frame: Decodable {
      let input: String
      let motion: String
      let output: String
    }
    struct Reference: Decodable {
      let model: String
      let width: Int
      let height: Int
      let frames: [Frame]
    }
    guard let path = ProcessInfo.processInfo.environment["MLXDLSS_SR_REFERENCE"] else {
      throw XCTSkip("Set MLXDLSS_SR_REFERENCE to a private original-library sequence")
    }
    let reference = try JSONDecoder().decode(
      Reference.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
    XCTAssertGreaterThan(reference.frames.count, 1)
    let model = try DLSSSuperResolver(packageURL: URL(fileURLWithPath: reference.model))
    let h = reference.height
    let w = reference.width
    func tensor(_ path: String, _ shape: [Int]) throws -> MLXArray {
      let data = try Data(contentsOf: URL(fileURLWithPath: path))
      XCTAssertEqual(data.count, shape.reduce(4, *))
      return MLXArray(data, shape, dtype: .float32)
    }
    var first: MLXArray?
    for frame in reference.frames {
      let input = try tensor(frame.input, [1, h, w, 3])
      let flow = try tensor(frame.motion, [1, h, w, 2])
      let output = try model.upscale(input, motion: flow)
      let expected = try tensor(frame.output, [1, h * 2, w * 2, 3])
      XCTAssertEqual(output.shape, expected.shape)
      XCTAssertTrue(isFinite(output).all().item(Bool.self))
      let error = abs(output - expected)
      XCTAssertLessThan(error.mean().item(Float.self), 0.00025)
      XCTAssertLessThan((error * error).mean().item(Float.self), 0.0000016)
      if first == nil { first = output }
    }
    model.reset()
    let input = try tensor(reference.frames[0].input, [1, h, w, 3])
    let replay = try model.upscale(input)
    XCTAssertEqual(abs(replay - first!).max().item(Float.self), 0)
    XCTAssertThrowsError(try model.upscale(zeros([1, h, w, 4])))
    XCTAssertThrowsError(try model.upscale(input, motion: zeros([1, h, w, 3])))
    XCTAssertThrowsError(
      try model.upscale(MLXArray.full([1, h, w, 3], values: MLXArray(Float.nan))))
    let odd = try model.upscale(zeros([1, 65, 97, 3]))
    XCTAssertEqual(odd.shape, [1, 130, 194, 3])
    XCTAssertTrue(isFinite(odd).all().item(Bool.self))
    XCTAssertLessThan(abs(odd).max().item(Float.self), 0.00001)
    let constant = try model.upscale(ones([1, 65, 97, 3]) * 0.4, reset: true)
    XCTAssertLessThan(abs(constant - 0.4).max().item(Float.self), 0.003)
  }
}
