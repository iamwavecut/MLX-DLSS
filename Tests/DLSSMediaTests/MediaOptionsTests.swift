import XCTest
@testable import DLSSMedia

final class MediaOptionsTests: XCTestCase {
  func testNewNativeJobsUseTemporalAndRejectInvalidRanges() throws {
    var options = MediaProcessingOptions(renderingModel: URL(fileURLWithPath: "/model"))
    XCTAssertTrue(options.temporal)
    try options.validate()
    options.frameLimit = 0
    XCTAssertThrowsError(try options.validate())
    options.frameLimit = nil
    for scale: Float in [0.25, 0.5, 1, 4] {
      options.processingScale = scale
      XCTAssertNoThrow(try options.validate())
    }
    for scale: Float in [.nan, .infinity, 0.24, 4.01] {
      options.processingScale = scale
      XCTAssertThrowsError(try options.validate())
    }
    XCTAssertThrowsError(try MediaProcessingOptions().validate())
  }

  func testSuperResolutionCanRunAloneButDoesNotEnableSlowMotion() throws {
    var options = MediaProcessingOptions(superResolutionWeights: URL(fileURLWithPath: "/vsr.safetensors"))
    try options.validate()
    options.slowMotion = true
    XCTAssertThrowsError(try options.validate())
  }
}
