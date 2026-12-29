import AVFoundation
import DLSSMLX
import XCTest
@testable import DLSSMedia

final class NativeSuperResolutionTests: XCTestCase, @unchecked Sendable {
  func testDLSSVideoPreviewExportAndImageRejectionWhenConfigured() async throws {
    guard #available(macOS 26.0, *) else { throw XCTSkip("Native video requires macOS 26") }
    guard let path = ProcessInfo.processInfo.environment["MLXDLSS_SR_MODEL"] else {
      throw XCTSkip("Set MLXDLSS_SR_MODEL to a locally prepared .srmodel")
    }
    let directory = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let input = directory.appendingPathComponent("input.mp4")
    let writer = try NativeVideoWriter(url: input, width: 96, height: 64, frameRate: 10,
      options: MediaProcessingOptions(), hasAudio: false)
    for index in 0..<6 {
      try await writer.append(NativeOpticalFlowTests.texture(width: 96, height: 64, dx: index, dy: 0),
        at: CMTime(value: Int64(index), timescale: 10))
    }
    try await writer.finish(at: CMTime(value: 6, timescale: 10))
    var options = MediaProcessingOptions(dlssSuperResolutionModel: URL(fileURLWithPath: path))
    options.motion = .vision
    let output = directory.appendingPathComponent("output.mp4")
    let result = try await NativeMediaProcessor().processVideo(input: input, output: output, options: options)
    XCTAssertEqual(result.inputFrames, 6)
    XCTAssertEqual(result.outputFrames, 6)
    XCTAssertEqual(result.motionBackend, "vision")
    XCTAssertGreaterThan(result.timing?.motionSeconds ?? 0, 0)
    XCTAssertGreaterThan(result.timing?.superResolutionSeconds ?? 0, 0)
    let reader = try await NativeVideoReader(url: output, options: MediaProcessingOptions())
    var count = 0
    while let frame = try await reader.next() {
      XCTAssertEqual(frame.rgb.width, 192)
      XCTAssertEqual(frame.rgb.height, 128)
      XCTAssertEqual(frame.time.seconds, Double(count)/10, accuracy: 1e-5)
      count += 1
    }
    XCTAssertEqual(count, 6)
    let session = try NativeMediaPreview()
    let request = MediaPreviewRequest(input: input, isVideo: true, time: 0.2, options: options)
    let preview = try await session.render(request)
    XCTAssertEqual(preview.processed.width, 192)
    XCTAssertEqual(preview.processed.height, 128)
    XCTAssertEqual(preview.historyFrames, 2)
    let replay = try await session.render(request)
    XCTAssertEqual(replay.processed.dataProvider!.data! as Data, preview.processed.dataProvider!.data! as Data)
    do {
      _ = try await NativeMediaProcessor().processImage(input: input, output: output, options: options)
      XCTFail("DLSS SR must not silently process images")
    } catch { XCTAssertTrue(error.localizedDescription.contains("requires video")) }
  }

  func testReusedSessionStartsFreshAfterCancelledExport() async throws {
    guard #available(macOS 26.0, *), let path = ProcessInfo.processInfo.environment["MLXDLSS_SR_MODEL"] else {
      throw XCTSkip("Set MLXDLSS_SR_MODEL for the SR session test on macOS 26 or newer")
    }
    let folder = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: folder) }
    let input = folder.appendingPathComponent("clip.mov")
    let package = folder.appendingPathComponent("copy.srmodel")
    try FileManager.default.createDirectory(at: package, withIntermediateDirectories: false)
    for name in ["manifest.json", "postprocess.metal", "weights.safetensors"] {
      let source = URL(fileURLWithPath: path).appendingPathComponent(name)
      try Data(contentsOf: source).write(to: package.appendingPathComponent(name))
    }
    var options = MediaProcessingOptions(dlssSuperResolutionModel: package)
    options.codec = .prores
    options.includeAudio = false
    let writer = try NativeVideoWriter(url: input, width: 96, height: 64, frameRate: 10, options: options, hasAudio: false)
    for i in 0..<4 {
      try await writer.append(NativeOpticalFlowTests.texture(width: 96, height: 64, dx: i * 3, dy: i),
        at: CMTime(value: Int64(i), timescale: 10))
    }
    try await writer.finish(at: CMTime(value: 4, timescale: 10))
    let processor = NativeMediaProcessor(reuseModels: true)
    let cancelled = folder.appendingPathComponent("cancelled.mov")
    let job = Task { [options] in
      try await processor.processVideo(input: input, output: cancelled, options: options) { _ in
        withUnsafeCurrentTask { $0?.cancel() }
      }
    }
    do {
      _ = try await job.value
      XCTFail("Cancelled export should not publish its output")
    } catch is CancellationError {}
    XCTAssertFalse(FileManager.default.fileExists(atPath: cancelled.path))
    var expected: [Data]?
    for i in 0...2 {
      if i == 2 { await processor.releaseModels() }
      let output = folder.appendingPathComponent("export-\(i).mov")
      let result = try await processor.processVideo(input: input, output: output, options: options)
      XCTAssertEqual(result.outputFrames, 4)
      let reader = try await NativeVideoReader(url: output, options: options)
      var frames = [Data]()
      while let frame = try await reader.next() {
        frames.append(frame.rgb.copyRGBData())
      }
      XCTAssertEqual(frames.count, 4)
      if let expected { XCTAssertEqual(expected, frames) }
      expected = frames
    }
    // A replacement at the same URL must be revalidated, even with a warm cache.
    try Data("{}".utf8).write(to: package.appendingPathComponent("manifest.json"), options: .atomic)
    let replaced = folder.appendingPathComponent("replaced.mov")
    do {
      _ = try await processor.processVideo(input: input, output: replaced, options: options)
      XCTFail("Reused the old model after its package changed")
    } catch is DecodingError {}
    XCTAssertFalse(FileManager.default.fileExists(atPath: replaced.path))
  }

  func testUpscaleOriginalsWithTemporalSRAndAutomaticMotion() async throws {
    guard #available(macOS 26.0, *) else { throw XCTSkip("Native video requires macOS 26") }
    let env = ProcessInfo.processInfo.environment
    guard let sr = env["MLXDLSS_SR_MODEL"], let fg = env["MLXDLSS_FG_WEIGHTS"] else {
      throw XCTSkip("Set MLXDLSS_SR_MODEL and MLXDLSS_FG_WEIGHTS to test joint temporal upscaling")
    }
    let directory = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let input = directory.appendingPathComponent("input.mp4")
    let writer = try NativeVideoWriter(url: input, width: 96, height: 64, frameRate: 10,
      options: MediaProcessingOptions(), hasAudio: false)
    for i in 0..<4 {
      try await writer.append(NativeOpticalFlowTests.texture(width: 96, height: 64, dx: i, dy: 0),
        at: CMTime(value: Int64(i), timescale: 10))
    }
    try await writer.finish(at: CMTime(value: 4, timescale: 10))
    var options = MediaProcessingOptions(frameGenerationWeights: URL(fileURLWithPath: fg),
      dlssSuperResolutionModel: URL(fileURLWithPath: sr))
    options.frameGenerationFactor = 3
    options.upscaleOriginalsOnly = true
    let output = directory.appendingPathComponent("output.mp4")
    let result = try await NativeMediaProcessor().processVideo(input: input, output: output, options: options)
    XCTAssertEqual(result.inputFrames, 4)
    XCTAssertEqual(result.outputFrames, 10)
    XCTAssertTrue(["videotoolbox", "vision"].contains(result.motionBackend))
    let reader = try await NativeVideoReader(url: output, options: MediaProcessingOptions())
    var count = 0
    while let frame = try await reader.next() {
      XCTAssertEqual(frame.rgb.width, 192)
      XCTAssertEqual(frame.rgb.height, 128)
      XCTAssertEqual(frame.time.seconds, Double(count) / 30, accuracy: 1e-5)
      count += 1
    }
    XCTAssertEqual(count, 10)
    options.reuseFrameGenerationMotion = true
    let joint = try await NativeMediaProcessor().processVideo(input: input,
      output: directory.appendingPathComponent("joint.mp4"), options: options)
    XCTAssertEqual(joint.motionBackend, "framegen")
    XCTAssertEqual(joint.outputFrames, 10)
    XCTAssertGreaterThan(joint.timing?.motionSeconds ?? 0, 0)
  }

  func testImagePreviewExportAndWeightChanges() async throws {
    guard #available(macOS 26.0, *) else { throw XCTSkip("Native preview requires macOS 26") }
    let directory = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let weights = try syntheticWeights(in: directory)
    let io = try NativeImageIO()
    let input = directory.appendingPathComponent("input.png")
    let output = directory.appendingPathComponent("output.png")
    try await io.write(NativeOpticalFlowTests.texture(width: 96, height: 64, dx: 0, dy: 0), to: input)
    let options = MediaProcessingOptions(superResolutionWeights: weights)
    let preview = try NativeMediaPreview()
    let request = MediaPreviewRequest(input: input, isVideo: false, options: options)
    let first = try await preview.render(request)
    XCTAssertEqual(first.processed.width, 192)
    XCTAssertEqual(first.processed.height, 128)
    XCTAssertEqual(first.original.width, 96)
    XCTAssertEqual(first.historyFrames, 0)
    _ = try await NativeMediaProcessor().processImage(input: input, output: output, options: options)
    let exported = try await io.displayImage(io.read(output))
    let actual = Array(exported.dataProvider!.data! as Data)
    let expected = Array(first.processed.dataProvider!.data! as Data)
    XCTAssertEqual(actual.count, expected.count)
    XCTAssertLessThanOrEqual(zip(actual, expected).map { abs(Int($0) - Int($1)) }.max()!, 1)
    let bypass = try await preview.render(.init(input: input, isVideo: false, options: MediaProcessingOptions()))
    XCTAssertEqual(bypass.processed.width, 96)
    var invalid = options
    invalid.superResolutionWeights = directory.appendingPathComponent("missing.safetensors")
    do {
      _ = try await preview.render(.init(input: input, isVideo: false, options: invalid))
      XCTFail("Missing weights must fail")
    } catch {}
    let recovered = try await preview.render(request)
    XCTAssertEqual(recovered.processed.dataProvider!.data! as Data, first.processed.dataProvider!.data! as Data)
    do {
      _ = try await NativeMediaProcessor().processImage(input: input, output: output, options: options)
      XCTFail("Existing output must be preserved")
    } catch {}
  }

  func testVideoDoublesSizeAndPreservesFramesAndTimestamps() async throws {
    guard #available(macOS 26.0, *) else { throw XCTSkip("Native video requires macOS 26") }
    let directory = try temporaryDirectory()
    defer { try? FileManager.default.removeItem(at: directory) }
    let input = directory.appendingPathComponent("input.mp4")
    let writer = try NativeVideoWriter(url: input, width: 96, height: 64, frameRate: 10,
      options: MediaProcessingOptions(), hasAudio: false)
    for index in 0..<3 {
      try await writer.append(NativeOpticalFlowTests.texture(width: 96, height: 64, dx: index, dy: 0),
        at: CMTime(value: Int64(index), timescale: 10))
    }
    try await writer.finish(at: CMTime(value: 3, timescale: 10))
    let options = MediaProcessingOptions(superResolutionWeights: try syntheticWeights(in: directory))
    let output = directory.appendingPathComponent("output.mp4")
    let result = try await NativeMediaProcessor().processVideo(input: input, output: output, options: options)
    XCTAssertEqual(result.inputFrames, 3)
    XCTAssertEqual(result.outputFrames, 3)
    XCTAssertEqual(result.motionBackend, "disabled")
    XCTAssertGreaterThan(result.timing?.superResolutionSeconds ?? 0, 0)
    let reader = try await NativeVideoReader(url: output, options: MediaProcessingOptions())
    var times: [Double] = []
    while let frame = try await reader.next() {
      XCTAssertEqual(frame.rgb.width, 192)
      XCTAssertEqual(frame.rgb.height, 128)
      times.append(frame.time.seconds)
    }
    XCTAssertEqual(times.count, 3)
    for (index, time) in times.enumerated() { XCTAssertEqual(time, Double(index) / 10, accuracy: 1e-5) }
    let preview = try await NativeMediaPreview().render(.init(input: input, isVideo: true, time: 0.1, options: options))
    XCTAssertEqual(preview.processed.width, 192)
    XCTAssertEqual(preview.time, 0.1, accuracy: 1e-5)
  }

  private func temporaryDirectory() throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("mlxdlss-vsr-test-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
  }

  private func syntheticWeights(in directory: URL) throws -> URL {
    var header: [String: Any] = [:]
    var offset = 0
    for (name, shape) in VideoSuperResolver.weightShapes.sorted(by: { $0.key < $1.key }) {
      let size = shape.reduce(1, *) * 2
      header[name] = ["dtype": "F16", "shape": shape, "data_offsets": [offset, offset + size]]
      offset += size
    }
    var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
    json.append(Data(repeating: 0x20, count: (8 - json.count % 8) % 8))
    var size = UInt64(json.count).littleEndian
    var data = withUnsafeBytes(of: &size) { Data($0) }
    data.append(json)
    data.append(Data(repeating: 0, count: offset))
    let url = directory.appendingPathComponent("synthetic.safetensors")
    try data.write(to: url)
    return url
  }
}
