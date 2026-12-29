import DLSSCore
import DLSSMLX
import Foundation
import MLX

/// Per-frame settings travel with the source, including queued frames.
public struct LiveRenderInput: Sendable {
  public enum Motion: Sendable {
    case estimate
    /// Pass nil for the first frame from a shared estimator.
    case shared(MLXVideoMotion?)
    case engine(MLXEngineGuides)
    case zero
  }

  public let frame: MLXVideoFrame
  public let context: NeuralRenderFrameContext
  public var motion: Motion
  public var controls: NeuralRenderingFeatureControls
  public var intensity: Float
  /// Use 1 for full resolution. A change discards temporal history.
  public var processingScale: Float = 1
  public var protectionMask: Data?

  public init(frame: MLXVideoFrame, context: NeuralRenderFrameContext, motion: Motion = .estimate,
              controls: NeuralRenderingFeatureControls = .init(), intensity: Float = 1,
              protectionMask: Data? = nil) {
    self.frame = frame
    self.context = context
    self.motion = motion
    self.controls = controls
    self.intensity = intensity
    self.protectionMask = protectionMask
  }
}

public struct LiveRenderResult: Sendable {
  public let frame: MLXVideoFrame
  public let context: NeuralRenderFrameContext
  public let historyReset: Bool
  /// Time from submission to evaluated RGB, including the wait for earlier work.
  public let latency: Duration
}

/// One active frame and at most one waiting frame. Await each call in sequence
/// for lossless delivery, or submit concurrently and count nil results as drops.
public final class LiveRenderSession: Sendable {
  private let queue: LatestFrameQueue<LiveRenderInput, LiveRenderResult>

  public init(packageURL: URL, depthInverted: Bool = false,
              opticalFlow: MediaMotion = .automatic, sceneCutThreshold: Float = 0.3) throws {
    guard sceneCutThreshold.isFinite, sceneCutThreshold >= 0 else {
      throw MLXMediaError("Invalid scene cut threshold")
    }
    let renderer = try LiveRenderer(packageURL: packageURL, depthInverted: depthInverted,
      opticalFlow: opticalFlow, sceneCutThreshold: sceneCutThreshold)
    queue = LatestFrameQueue { input, submitted in
      try await renderer.process(input, submitted: submitted)
    }
  }

  /// A dropped input never updates history. Callers must supply the original
  /// capture index, including any gaps.
  public func submit(_ input: LiveRenderInput) async throws -> LiveRenderResult? {
    try await queue.submit(input)
  }

  /// Drain outstanding work. Subsequent submissions fail.
  public func finish() async { await queue.finish() }
}

final class LatestFrameQueue<Input: Sendable, Output: Sendable>: Sendable {
  private struct Job: Sendable {
    let input: Input
    let start: ContinuousClock.Instant
    let reply: CheckedContinuation<Output?, Error>
  }
  private let inlet: AsyncStream<Job>.Continuation
  private let worker: Task<Void, Never>

  init(process: @escaping @Sendable (Input, ContinuousClock.Instant) async throws -> Output) {
    let (stream, inlet) = AsyncStream<Job>.makeStream(bufferingPolicy: .bufferingNewest(1))
    self.inlet = inlet
    worker = Task.detached {
      await MLX.Stream.withNewDefaultStream(device: .gpu) {
        for await job in stream {
          do { job.reply.resume(returning: try await process(job.input, job.start)) }
          catch { job.reply.resume(throwing: error) }
        }
      }
    }
  }

  deinit { inlet.finish() }

  func submit(_ input: Input) async throws -> Output? {
    try Task.checkCancellation()
    return try await withCheckedThrowingContinuation { reply in
      switch inlet.yield(Job(input: input, start: .now, reply: reply)) {
      case .enqueued: break
      case .dropped(let old): old.reply.resume(returning: nil)
      case .terminated: reply.resume(throwing: MLXMediaError("Live session has finished"))
      @unknown default: reply.resume(throwing: MLXMediaError("Unexpected queue state"))
      }
    }
  }

  func finish() async {
    inlet.finish()
    await worker.value
  }
}

private actor LiveRenderer {
  private enum Source { case estimate, shared, engine, zero }
  private struct Previous {
    let context: NeuralRenderFrameContext
    let source: Source
    let size: MLXVideoOutputOptions
    let processingScale: Float
  }

  private let backend: MLXNeuralRenderingDeviceTemporalBackend
  private let opticalFlow: MediaMotion
  private let threshold: Float
  private var flow: NativeOpticalFlow?
  private var previous: Previous?

  init(packageURL: URL, depthInverted: Bool, opticalFlow: MediaMotion, sceneCutThreshold: Float) throws {
    backend = try MLXNeuralRenderingDeviceTemporalBackend(packageURL: packageURL,
      executionMode: .metalFused, computePrecision: .float16, depthInverted: depthInverted)
    self.opticalFlow = opticalFlow
    threshold = sceneCutThreshold
  }

  func process(_ input: LiveRenderInput, submitted: ContinuousClock.Instant) async throws -> LiveRenderResult {
    let frame = input.frame, context = input.context
    let size = try MLXVideoOutputOptions(width: frame.width, height: frame.height)
    let controls = input.controls
    guard (0.25...4).contains(input.processingScale), controls.normalizedStyle.isFinite, controls.localToneStrength.isFinite,
      controls.localStructureStrength.isFinite, input.intensity.isFinite, (0...2).contains(input.intensity),
      input.protectionMask.map({ $0.count == frame.width * frame.height }) ?? true
    else { throw MLXMediaError("Invalid live controls or mask extent") }

    let source: Source
    var motion: MLXVideoMotion?
    var guides: MLXEngineGuides?
    switch input.motion {
    case .estimate: source = opticalFlow == .zero ? .zero : .estimate
    case .shared(let field): source = .shared; motion = field
    case .engine(let engine): source = .engine; guides = engine
    case .zero: source = .zero
    }
    let discontinuous = previous.map {
      $0.context.streamID != context.streamID || $0.context.frameIndex == UInt64.max ||
        $0.context.frameIndex + 1 != context.frameIndex || $0.source != source || $0.size != size ||
        $0.processingScale != input.processingScale
    } ?? true
    let reset = discontinuous || context.discontinuity != nil || (source == .shared && motion == nil)
    if previous?.size != size || source != .estimate { flow = nil }
    // A failed frame may have advanced the flow estimator. Force a fresh pair on retry.
    previous = nil
    if source == .estimate {
      if flow == nil { flow = try NativeOpticalFlow(width: frame.width, height: frame.height, mode: opticalFlow) }
      if reset { await flow?.reset() }
      motion = try await flow?.prepare(frame, index: Int(context.frameIndex % UInt64(Int32.max)),
        sceneCutThreshold: threshold)
    }
    let actual = NeuralRenderFrameContext(streamID: context.streamID, frameIndex: context.frameIndex,
      discontinuity: context.discontinuity ?? (reset ? .explicit : nil))
    var result = try await backend.renderVideoFrame(frame, motion: motion, context: actual,
      processingScale: input.processingScale, outputOptions: size, featureControls: controls, intensity: input.intensity, engineGuides: guides)
    if let mask = input.protectionMask { result = try result.protecting(mask, original: frame) }
    previous = Previous(context: context, source: source, size: size, processingScale: input.processingScale)
    return LiveRenderResult(frame: result, context: context, historyReset: reset || motion?.reset == true,
      latency: submitted.duration(to: .now))
  }
}
