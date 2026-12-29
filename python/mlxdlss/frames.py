"""In-memory RGB clips for node hosts. The caller owns the reusable models."""
from __future__ import annotations

from itertools import chain, groupby
from typing import Callable, Iterable, Iterator

import numpy as np
import torch

from .framegen import FrameGenerator
from .framegen_video import FrameGenOptions
from .pipeline import NeuralRenderingPipeline
from .video import ConvertOptions
from .video_pipeline import FrameGenerationStage, NeuralRenderStage, _close


def _rgb(frame: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(frame, torch.Tensor):
        if frame.is_floating_point():
            frame = frame.float()
        frame = frame.detach().cpu().numpy()
    if frame.ndim != 3 or frame.shape[-1] != 3 or min(frame.shape[:2]) < 1:
        raise ValueError("expected HWC RGB or an NHWC batch")
    if frame.dtype == np.uint8:
        return frame.astype(np.float32) / 255
    if not np.issubdtype(frame.dtype, np.floating):
        raise ValueError("expected uint8 or floating-point RGB")
    result = np.array(frame, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
        raise ValueError("expected finite RGB in [0, 1]")
    return result


def iter_frames(
    frames: Iterable[np.ndarray | torch.Tensor],
    *,
    pipeline: NeuralRenderingPipeline | None = None,
    generator: FrameGenerator | None = None,
    rendering: ConvertOptions | None = None,
    generation: FrameGenOptions | None = None,
    order: str = "nr-fg",
    cut_before: Iterable[int] = (),
    cut_threshold: float | None = None,
    check_cancel: Callable[[], None] | None = None,
) -> Iterator[np.ndarray]:
    """Yield float32 HWC frames from frames or batches, without a video file.

    Reuse torch models across calls. History belongs to this call only. A cut
    starts a fresh sequence and holds the last output for the intervening FG
    phases. Cut indices are zero-based source indices. Optional automatic cuts
    use mean absolute RGB change, independent of NR's own history test.
    A host may raise from check_cancel or close the iterator to stop early.
    """
    rendering = rendering or ConvertOptions()
    generation = generation or FrameGenOptions()
    if order not in ("nr-fg", "fg-nr"):
        raise ValueError("order must be nr-fg or fg-nr")
    if rendering.backend != "torch" or generation.backend != "torch":
        raise ValueError("iter_frames takes loaded torch models")
    if rendering.batch < 1 or generation.batch < 1 or generation.factor < 2:
        raise ValueError("batch must be positive and factor must be at least 2")
    if cut_threshold is not None and not 0 < cut_threshold <= 1:
        raise ValueError("cut_threshold must be in (0, 1]")
    cuts = set(cut_before)
    source = iter(frames)

    def inputs():
        previous = None
        index = scene = 0
        for item in source:
            for frame in item if item.ndim == 4 else (item,):
                if check_cancel:
                    check_cancel()
                rgb = _rgb(frame)
                if previous is not None:
                    if previous.shape != rgb.shape:
                        raise ValueError("inconsistent RGB dimensions")
                    if index in cuts or (cut_threshold is not None and
                                         np.abs(rgb - previous).mean() >= cut_threshold):
                        scene += 1
                yield scene, rgb
                previous = rgb
                index += 1

    try:
        last = None
        for _, group in groupby(inputs(), key=lambda item: item[0]):
            if last is not None and generator is not None:
                for _ in range(generation.factor - 1):
                    if check_cancel:
                        check_cancel()
                    yield last.copy()
            _, first = next(group)
            height, width = first.shape[:2]
            sequence = chain((first,), (rgb for _, rgb in group))
            for effect in order.split("-"):
                if effect == "nr" and pipeline is not None:
                    sequence = NeuralRenderStage(pipeline, rendering).apply(sequence, width, height)
                elif effect == "fg" and generator is not None:
                    sequence = FrameGenerationStage(generator, generation, floating=True).apply(sequence, width, height)
            try:
                for output in sequence:
                    if check_cancel:
                        check_cancel()
                    if generator is not None:
                        last = output.copy()
                    yield output
            finally:
                _close(sequence)
    finally:
        _close(source)
