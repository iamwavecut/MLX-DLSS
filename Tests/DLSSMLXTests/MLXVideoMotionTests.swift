import CoreVideo
import Foundation
import MLX
import XCTest
@testable import DLSSMLX

final class MLXVideoMotionTests: XCTestCase {
  func testTinyConstantBuffersRejectInvalidMotionWithoutPassingNaNToRendering() throws {
    let current = try frame(0.25), previous = try frame(0.25)
    let zero = try flow(0, 0)
    let valid = try MLXVideoMotion(current: current, previous: previous,
      backward: zero, forward: zero, units: .sourcePixels)
    XCTAssertEqual(valid.reliableFraction, 1)
    XCTAssertEqual(valid.warpedLumaError, 0)
    XCTAssertFalse(valid.reset)
    let invalid = try MLXVideoMotion(current: current, previous: previous,
      backward: flow(.nan, .infinity), forward: zero, units: .sourcePixels, sceneCutThreshold: 0)
    XCTAssertEqual(invalid.vectors.asArray(Float.self), [0, 0, 0, 0])
    XCTAssertEqual(invalid.confidence.asArray(Float.self), [0, 0])
    XCTAssertEqual(invalid.reliableFraction, 0)
    XCTAssertFalse(invalid.reset, "Disabling cut detection must still sanitize invalid vectors")
  }

  func testSceneCutAndDisabledCutDetectionUseIndependentLumaEvidence() throws {
    let zero = try flow(0, 0)
    for threshold: Float in [0, 0.3] {
      let cut = try MLXVideoMotion(current: frame(1), previous: frame(0),
        backward: zero, forward: zero, units: .normalizedUV, sceneCutThreshold: threshold)
      XCTAssertEqual(cut.warpedLumaError, 1, accuracy: 1e-6)
      XCTAssertEqual(cut.reliableFraction, 0)
      XCTAssertEqual(cut.reset, threshold > 0)
      XCTAssertEqual(try cut.resampled(width: 1, height: 2).reset, cut.reset)
    }
  }

  func testResampledMotionKeepsNormalizedVectorsAndSceneCutStatistics() throws {
    let motion = try MLXVideoMotion(current: frame(0.25), previous: frame(0.25),
      backward: flow(0.125, -0.25), forward: flow(-0.125, 0.25), units: .normalizedUV)
    XCTAssertTrue(try motion.resampled(width: 2, height: 1) === motion)
    let larger = try motion.resampled(width: 4, height: 3)
    XCTAssertEqual(larger.vectors.shape, [1, 3, 4, 2])
    XCTAssertEqual(larger.confidence.shape, [1, 3, 4, 1])
    for (index, value) in larger.vectors.asArray(Float.self).enumerated() {
      XCTAssertEqual(value, index % 2 == 0 ? 0.125 : -0.25, accuracy: 1e-6)
    }
    let source = motion.confidence.asArray(Float.self)
    XCTAssertEqual(Set(source).count, 1, "Constant frames give uniform confidence")
    XCTAssertEqual(larger.confidence.asArray(Float.self), [Float](repeating: source[0], count: 12))
    XCTAssertEqual(larger.reliableFraction, motion.reliableFraction)
    XCTAssertEqual(larger.warpedLumaError, motion.warpedLumaError)
    XCTAssertEqual(larger.reset, motion.reset)
  }

  func testResamplingInterpolatesUVButKeepsConfidenceEdges() throws {
    let source = try frame(0.25, width: 8)
    let motion = try MLXVideoMotion(current: source, previous: source,
      backward: flow(0, 0, lastX: 0.5), forward: flow(0, 0), units: .sourcePixels)
    // The last vector points outside the frame. Erosion rejects the last four pixels.
    XCTAssertEqual(motion.confidence.asArray(Float.self), [1, 1, 1, 1, 0, 0, 0, 0])
    let large = try motion.resampled(width: 16, height: 1)
    XCTAssertEqual(large.confidence.asArray(Float.self), [Float](repeating: 1, count: 8)
      + [Float](repeating: 0, count: 8))
    let small = try motion.resampled(width: 4, height: 1)
    XCTAssertEqual(small.confidence.asArray(Float.self), [1, 1, 0, 0])
    let vectors = motion.vectors.asArray(Float.self)
    XCTAssertEqual(small.vectors.asArray(Float.self)[2], (vectors[4] + vectors[6]) / 2, accuracy: 1e-6)
    XCTAssertEqual(large.vectors.asArray(Float.self)[14], 0.75 * vectors[6] + 0.25 * vectors[8], accuracy: 1e-6)
    XCTAssertEqual(large.reliableFraction, 0.5)
  }

  func testResamplingRejectsInvalidExtentsBeforeAllocating() throws {
    let source = try frame(0)
    let motion = try MLXVideoMotion(current: source, previous: source,
      backward: flow(0, 0), forward: flow(0, 0), units: .normalizedUV)
    for (width, height) in [(0, 1), (1, -1), (Int.max, 2), (1, Int.max), (65536, 65536)] {
      XCTAssertThrowsError(try motion.resampled(width: width, height: height))
    }
  }

  private func frame(_ value: Float, width: Int = 2) throws -> MLXVideoFrame {
    try [Float](repeating: value, count: width * 3).withUnsafeBytes {
      try MLXVideoFrame(rgb: Data($0), width: width, height: 1)
    }
  }

  private func flow(_ x: Float, _ y: Float, lastX: Float? = nil) throws -> MLXPixelBuffer {
    var buffer: CVPixelBuffer?
    let status = CVPixelBufferCreate(nil, lastX == nil ? 1 : 2, 1, kCVPixelFormatType_TwoComponent32Float,
      [kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary, &buffer)
    XCTAssertEqual(status, kCVReturnSuccess)
    let pixels = try XCTUnwrap(buffer)
    CVPixelBufferLockBaseAddress(pixels, [])
    defer { CVPixelBufferUnlockBaseAddress(pixels, []) }
    let values = CVPixelBufferGetBaseAddress(pixels)!.assumingMemoryBound(to: Float.self)
    values[0] = x; values[1] = y
    if let lastX { values[2] = lastX; values[3] = y }
    return MLXPixelBuffer(pixels)
  }
}
