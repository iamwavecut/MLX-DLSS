import DLSSCore
import DLSSMLX
import DLSSMedia
import Foundation

// A C caller owns one retained session and serializes calls on a host worker.
// Input data is copied before dispatch. No caller-owned pointers cross tasks.
@_cdecl("mlxdlss_live_create")
public func liveCreate(_ path: UnsafePointer<CChar>?, _ reversedDepth: Int32) -> UnsafeMutableRawPointer? {
  guard let path, let name = String(validatingCString: path),
    let session = try? LiveRenderSession(packageURL: URL(fileURLWithPath: name), depthInverted: reversedDepth != 0)
  else { return nil }
  return Unmanaged.passRetained(session).toOpaque()
}

private final class Reply: @unchecked Sendable {
  let ready = DispatchSemaphore(value: 0)
  // Only the producer writes, and the caller reads after the semaphore.
  var data: Data?
}

@_cdecl("mlxdlss_live_render")
public func liveRender(_ handle: UnsafeMutableRawPointer?, _ rgb: UnsafeMutablePointer<Float>?,
                       _ width: Int32, _ height: Int32, _ index: UInt64,
                       _ motion: UnsafePointer<Float>?, _ depth: UnsafePointer<Float>?,
                       _ mask: UnsafePointer<UInt8>?, _ reset: Int32, _ style: Int32, _ intensity: Float) -> Int32 {
  let profiles: [NeuralRenderingControlProfile] = [.standard, .natural, .cinematic, .neutral]
  guard let handle, let rgb, width > 0, height > 0, width <= Int32.max / height / 3,
    (motion == nil) == (depth == nil), profiles.indices.contains(Int(style)),
    intensity.isFinite, (0...2).contains(intensity) else { return 1 }
  let session = Unmanaged<LiveRenderSession>.fromOpaque(handle).takeUnretainedValue()
  let w = Int(width), h = Int(height), pixels = w * h
  do {
    let frame = try MLXVideoFrame(rgb: Data(bytes: rgb, count: pixels * 12), width: w, height: h)
    let source: LiveRenderInput.Motion
    if let motion, let depth {
      source = .engine(try MLXEngineGuides(width: w, height: h, motionUV: Data(bytes: motion, count: pixels * 8),
        depth: Data(bytes: depth, count: pixels * 4)))
    } else { source = .estimate }
    let input = LiveRenderInput(frame: frame, context: .init(streamID: 0, frameIndex: index,
      discontinuity: reset == 0 ? nil : .explicit), motion: source, controls: profiles[Int(style)].featureControls,
      intensity: intensity, protectionMask: mask.map { Data(bytes: $0, count: pixels) })
    let reply = Reply()
    Task.detached {
      defer { reply.ready.signal() }
      reply.data = try? await session.submit(input)?.frame.copyRGBData()
    }
    reply.ready.wait()
    guard let output = reply.data, output.count == pixels * 12 else { return 2 }
    output.copyBytes(to: UnsafeMutableRawBufferPointer(start: rgb, count: output.count))
    return 0
  } catch { return 1 }
}

@_cdecl("mlxdlss_live_destroy")
public func liveDestroy(_ handle: UnsafeMutableRawPointer?) {
  if let handle { Unmanaged<LiveRenderSession>.fromOpaque(handle).release() }
}
