import Foundation
import MLX

/// Tightly packed float32 current-to-previous UV offsets and device depth.
/// Depth polarity is fixed when the renderer is created. Both planes cover
/// the source image, before any processing scale is applied.
public final class MLXEngineGuides: @unchecked Sendable {
  let vectors: MLXArray
  let depth: MLXArray
  public let width: Int
  public let height: Int

  public init(width: Int, height: Int, motionUV: Data, depth: Data) throws {
    guard width > 0, height > 0, width <= Int(Int32.max) / height / 3,
      motionUV.count == width * height * 8, depth.count == width * height * 4
    else { throw MLXMediaError("Expected float32 UV pairs and one depth per source pixel") }
    // Never use NaNs or unbounded coordinates in the reprojection kernel.
    let raw = MLXArray(motionUV, [1, height, width, 2], dtype: .float32)
    let z = MLXArray(depth, [1, height, width, 1], dtype: .float32)
    guard (isFinite(raw).all() .&& isFinite(z).all()).item(Bool.self) else {
      throw MLXMediaError("Motion and depth must be finite")
    }
    self.width = width
    self.height = height
    self.vectors = clip(raw, min: -2, max: 2)
    self.depth = z
    eval(vectors, z)
  }
}

extension MLXVideoFrame {
  /// Restore source pixels after display composition. The caller supplies
  /// a tightly packed 8-bit matte, e.g. from a HUD plane or face segmentation.
  /// White passes the original through. Black keeps the rendered pixel.
  public func protecting(_ mask: Data, original: MLXVideoFrame) throws -> MLXVideoFrame {
    guard width == original.width, height == original.height, mask.count == width * height else {
      throw MLXMediaError("Protection mask must match the source frame")
    }
    let alpha = MLXArray(mask, [1, height, width, 1], dtype: .uint8).asType(.float32) / 255
    return MLXVideoFrame(which(alpha .== 1, original.array, array * (1 - alpha) + original.array * alpha))
  }
}
