import DLSSCore
import DLSSMLX
import Foundation
import XCTest
@testable import DLSSMedia

final class LiveRenderSessionTests: XCTestCase, @unchecked Sendable {
  private func rgb(_ value: Float, width: Int = 64, height: Int = 64) throws -> MLXVideoFrame {
    let data = [Float](repeating: value, count: width * height * 3).withUnsafeBytes { Data($0) }
    return try MLXVideoFrame(rgb: data, width: width, height: height)
  }

  func testGuidesAndMaskValidatePlanesAndBlend() throws {
    let zero = Data(count: 8)
    XCTAssertThrowsError(try MLXEngineGuides(width: 1, height: 1, motionUV: zero, depth: zero))
    let bad = [Float.nan, 0].withUnsafeBytes { Data($0) }
    XCTAssertThrowsError(try MLXEngineGuides(width: 1, height: 1, motionUV: bad, depth: Data(count: 4)))
    let image = try rgb(0, width: 3, height: 1)
    let original = try rgb(1, width: 3, height: 1)
    XCTAssertThrowsError(try image.protecting(zero, original: original))
    let protected = try image.protecting(Data([0, 128, 255]), original: original)
    let values = protected.copyRGBData().withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    XCTAssertEqual(values[0], 0)
    XCTAssertEqual(values[4], 128 / 255, accuracy: 1e-6)
    XCTAssertEqual(values[8], 1)
  }

  func testQueueRetainsOneWaitingFrameAndDrains() async throws {
    let (started, didStart) = AsyncStream<Void>.makeStream()
    let (gate, release) = AsyncStream<Void>.makeStream()
    let queue = LatestFrameQueue<Int, Int> { number, _ in
      if number == 0 {
        didStart.finish()
        for await _ in gate {}
      }
      return number
    }
    let first = Task { try await queue.submit(0) }
    for await _ in started {}
    var drops = 0, completed = 0
    try await withThrowingTaskGroup(of: Int?.self) { tasks in
      for index in 1...8 { tasks.addTask { try await queue.submit(index) } }
      for try await value in tasks {
        if value == nil { drops += 1 } else { completed += 1 }
        if drops == 7 { release.finish() }
      }
    }
    let initial = try await first.value
    XCTAssertEqual(initial, 0)
    XCTAssertEqual(drops, 7)
    XCTAssertEqual(completed, 1)
    await queue.finish()
    do { _ = try await queue.submit(9); XCTFail("Accepted work after finish") }
    catch is MLXMediaError {}
  }

  func testExternalOneEstimateForTwoLiveSizes() async throws {
    guard let path = ProcessInfo.processInfo.environment["MLXDLSS_NEURAL_RENDERING_PACKAGE"] else {
      throw XCTSkip("Set MLXDLSS_NEURAL_RENDERING_PACKAGE")
    }
    let frames = try [rgb(0.35), rgb(0.35, width: 96, height: 96)]
    let sessions = try frames.map { _ in try LiveRenderSession(packageURL: URL(fileURLWithPath: path)) }
    let flow = try NativeOpticalFlow(width: 64, height: 64)
    for index in 0...1 {
      let estimate = try await flow.prepare(frames[0], index: index, sceneCutThreshold: 0.3)
      XCTAssertEqual(estimate == nil, index == 0)
      for (session, frame) in zip(sessions, frames) {
        let field = try estimate?.resampled(width: frame.width, height: frame.height)
        let input = LiveRenderInput(frame: frame, context: .init(streamID: 1, frameIndex: UInt64(index)),
          motion: .shared(field))
        let result = try await session.submit(input)
        let output = try XCTUnwrap(result)
        XCTAssertEqual(output.historyReset, index == 0)
        XCTAssertEqual(output.frame.width, frame.width)
      }
    }
    for session in sessions { await session.finish() }
  }

  func testExternalLiveControlsGuidesAndDiscontinuities() async throws {
    guard let path = ProcessInfo.processInfo.environment["MLXDLSS_NEURAL_RENDERING_PACKAGE"] else {
      throw XCTSkip("Set MLXDLSS_NEURAL_RENDERING_PACKAGE")
    }
    let session = try LiveRenderSession(packageURL: URL(fileURLWithPath: path), depthInverted: true)
    let frame = try rgb(0.35)
    let guides = try MLXEngineGuides(width: 64, height: 64, motionUV: Data(count: 64 * 64 * 8),
      depth: Data(count: 64 * 64 * 4))
    for (i, index) in [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11].enumerated() {
      let context = NeuralRenderFrameContext(streamID: i >= 5 ? 2 : 1, frameIndex: UInt64(index),
        discontinuity: i == 4 ? .sceneCut : nil)
      var input = LiveRenderInput(frame: frame, context: context,
        motion: i < 3 ? .engine(guides) : i < 7 ? .zero : .estimate,
        controls: (i == 1 ? NeuralRenderingControlProfile.natural : .standard).featureControls,
        intensity: i == 1 ? 0.5 : 1, protectionMask: i == 6 ? Data(repeating: 255, count: 4096) : nil)
      if i < 3 || i >= 9 { input.processingScale = 0.5 }
      let result = try await session.submit(input)
      let output = try XCTUnwrap(result)
      XCTAssertEqual(output.historyReset, ![1, 6, 8, 10].contains(i))
      XCTAssertEqual(output.context, context)
      XCTAssertGreaterThan(output.latency, .zero)
      if i == 6 { XCTAssertEqual(output.frame.copyRGBData(), frame.copyRGBData()) }
      print("live-session frame \(index) reset \(output.historyReset) latency \(output.latency)")
    }
    await session.finish()
  }
}
