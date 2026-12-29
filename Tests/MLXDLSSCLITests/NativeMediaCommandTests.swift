import DLSSCore
import XCTest
@testable import mlxdlss

final class NativeMediaCommandTests: XCTestCase {
  func testFGMotionRequiresCompatibleTemporalExport() throws {
    let base = ["input.mov", "--output", "result.mov", "--sr-model", "sr", "--framegen-weights", "fg"]
    let flag = ["--reuse-fg-motion", "on"]
    XCTAssertThrowsError(try ProcessMediaCommand.parse(arguments: base + flag, video: true))
    let pair = base + ["--upscale-originals-only", "on"]
    XCTAssertFalse(try ProcessMediaCommand.parse(arguments: pair, video: true).options.reuseFrameGenerationMotion)
    XCTAssertTrue(try ProcessMediaCommand.parse(arguments: pair + flag, video: true).options.reuseFrameGenerationMotion)
    for conflict in [["--model", "nr"], ["--motion", "vision"], ["--temporal", "off"]] {
      XCTAssertThrowsError(try ProcessMediaCommand.parse(arguments: pair + flag + conflict, video: true))
    }
  }

  func testUpscaleOriginalsOnlyRequiresCompatibleVideoEffects() throws {
    let source = ["input.mov", "--output", "result.mov"]
    let fg = ["--framegen-weights", "fg.safetensors"]
    let fast = ["--upscale-originals-only", "on"]
    XCTAssertThrowsError(try ProcessMediaCommand.parse(arguments: source + fg + fast, video: true))
    for key in ["--vsr-weights", "--sr-model"] {
      let args = source + [key, "weights"]
      XCTAssertThrowsError(try ProcessMediaCommand.parse(arguments: args + fast, video: true))
      let pair = args + fg
      XCTAssertFalse(try ProcessMediaCommand.parse(arguments: pair, video: true).options.upscaleOriginalsOnly)
      XCTAssertTrue(try ProcessMediaCommand.parse(arguments: pair + fast, video: true).options.upscaleOriginalsOnly)
      XCTAssertThrowsError(try ProcessMediaCommand.parse(arguments: pair + fast + ["--order", "fg-nr"], video: true))
    }
    XCTAssertThrowsError(try ProcessMediaCommand.parse(arguments: source + ["--vsr-weights", "vsr"] + fast, video: false))
  }

  func testDLSSSuperResolutionIsVideoOnlyAndExclusive() throws {
    let base = ["input.mp4", "--sr-model", "model.srmodel", "--output", "result.mp4"]
    let parsed = try ProcessMediaCommand.parse(arguments: base, video: true)
    XCTAssertEqual(parsed.options.dlssSuperResolutionModel?.lastPathComponent, "model.srmodel")
    XCTAssertTrue(parsed.options.temporal)
    XCTAssertNil(parsed.options.superResolutionWeights)
    XCTAssertThrowsError(try ProcessMediaCommand.parse(arguments: base, video: false))
    XCTAssertThrowsError(try ProcessMediaCommand.parse(arguments: base + ["--vsr-weights", "vsr.safetensors"], video: true))
  }

  func testNativeVideoDefaultsAndStrictOptions() throws {
    let base = ["input.mp4", "--model", "model.dlssmodel", "--output", "result.mp4"]
    let parsed = try ProcessMediaCommand.parse(arguments: base, video: true)
    XCTAssertTrue(parsed.options.temporal)
    XCTAssertEqual(parsed.options.profile, .standard)
    for invalid in [["--temporal", "maybe"], ["--frames", "0"], ["--motion", "unknown"],
      ["--processing-scale", "nan"], ["--output", "duplicate.mp4"], ["--frames"]] {
      XCTAssertThrowsError(try ProcessMediaCommand.parse(arguments: base + invalid, video: true))
    }
    XCTAssertThrowsError(try ProcessMediaCommand.parse(arguments: ["input.mp4", "--output", "result.mp4"], video: true))
  }

  func testImagesUseNaturalProfileAndRejectVideoControls() throws {
    let base = ["input.png", "--model", "model.dlssmodel", "--output", "result.png"]
    let parsed = try ProcessMediaCommand.parse(arguments: base, video: false)
    XCTAssertEqual(parsed.options.profile, .natural)
    XCTAssertThrowsError(try ProcessMediaCommand.parse(arguments: base + ["--factor", "4"], video: false))
  }

  func testSuperResolutionWorksAloneForImagesAndVideos() throws {
    let base = ["input.png", "--vsr-weights", "vsr.safetensors", "--output", "result.png"]
    for video in [false, true] {
      let parsed = try ProcessMediaCommand.parse(arguments: base, video: video)
      XCTAssertEqual(parsed.options.superResolutionWeights?.lastPathComponent, "vsr.safetensors")
      XCTAssertNil(parsed.options.renderingModel)
      XCTAssertThrowsError(try ProcessMediaCommand.parse(arguments: base + ["--vsr-weights", "other"], video: video))
    }
  }

  func testPreviewAllowsOriginalAndValidatesSuperResolutionOptions() throws {
    let base = ["input.png", "--output", "input.png"]
    XCTAssertNoThrow(try ProcessMediaCommand.parse(arguments: base, video: false, requireEffect: false))
    let vsr = base + ["--vsr-weights", "vsr.safetensors"]
    XCTAssertNoThrow(try ProcessMediaCommand.parse(arguments: vsr, video: false, requireEffect: false))
    XCTAssertThrowsError(try ProcessMediaCommand.parse(
      arguments: vsr + ["--processing-scale", "0"], video: false, requireEffect: false))
  }
}
