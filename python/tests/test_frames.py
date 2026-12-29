import unittest

import numpy as np
import torch

from mlxdlss import ConvertOptions, FrameGenOptions, iter_frames
from .test_video_temporal_quality import ProbePipeline


class Midpoints:
    def generate_pairs(self, frames, factor, *, as_uint8):
        assert not as_uint8
        return [[a + (b - a) * (i / factor) for i in range(1, factor)]
                for a, b in zip(frames, frames[1:])]


class FrameIteratorTests(unittest.TestCase):
    def test_batch_edges_and_cuts(self):
        frames = torch.tensor([0, 50, 200, 250], dtype=torch.uint8)[:, None, None, None].expand(-1, 8, 8, 3)
        for kwargs in (dict(cut_before=[2]), dict(cut_threshold=0.5)):
            output = list(iter_frames([frames[:1], frames[1:]], generator=Midpoints(), **kwargs))
            np.testing.assert_allclose(np.stack(output)[:, 0, 0, 0] * 255, [0, 25, 50, 50, 200, 225, 250], atol=1e-4)

    def test_orders_reuse_model_without_carrying_history(self):
        pipeline = ProbePipeline()
        frames = np.random.default_rng(1).random((4, 17, 19, 3), dtype=np.float32)
        for order, calls in (("nr-fg", 4), ("fg-nr", 6)):
            args = dict(pipeline=pipeline, rendering=ConvertOptions(motion="zero"),
                        generator=Midpoints(), generation=FrameGenOptions(batch=1), order=order, cut_before=[2])
            pipeline.inputs.clear()
            first = list(iter_frames(frames, **args))
            self.assertEqual(len(pipeline.inputs), calls)
            self.assertEqual(len(first), 7)
            np.testing.assert_array_equal(first[2], first[3])
            np.testing.assert_array_equal(first, list(iter_frames(frames, **args)))

    def test_cancellation_closes_source_and_limits_read_ahead(self):
        seen = []
        def source():
            try:
                for i in range(1000):
                    seen.append(i)
                    yield np.zeros((8, 8, 3), np.float32)
            finally:
                seen.append("closed")
        def cancel():
            if len(seen) > 4:
                raise InterruptedError()
        stream = iter_frames(source(), generator=Midpoints(), generation=FrameGenOptions(batch=2), check_cancel=cancel)
        next(stream)
        self.assertLessEqual(len(seen), 2)
        with self.assertRaises(InterruptedError):
            list(stream)
        self.assertEqual(seen[-1], "closed")

    def test_invalid_inputs(self):
        for frame in [np.ones((4, 5)), np.full((2, 3, 3), np.nan), torch.ones(3, 4, 5), torch.ones(4, 5, 3) * 2]:
            with self.assertRaises(ValueError):
                list(iter_frames([frame]))
