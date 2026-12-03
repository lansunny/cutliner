"""Small deterministic parity cases; no media, model downloads, or DB writes."""
import importlib.util
import unittest

import numpy as np

from mini_agent.video.person_index import Track, summarize


class GpuClusterParityTest(unittest.TestCase):
    def setUp(self):
        for package in ("torch", "torchvision", "onnx", "onnxruntime", "cv2"):
            if importlib.util.find_spec(package) is None:
                self.skipTest(f"Optional GPU dependency not installed: {package}")
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

    @staticmethod
    def track(shot, span, direction, name, hits):
        value = np.zeros(128, np.float32)
        value[:len(direction)] = direction
        value /= np.linalg.norm(value)
        track = Track(shot)
        track.add(0, span, (0, 0, 40, 40), value, .8, lambda: name)
        track.count = hits
        return track

    def test_tiled_similarity_matches_cpu_grouping_rules(self):
        from mini_agent.video.person_index_gpu import summarize_cuda
        first = self.track(0, (0, 5), (1, 0), "first", 20)
        same_shot_other = self.track(0, (2, 5.5), (.99, .12), "other", 14)
        later = self.track(1, (8, 8.25), (1, -.4), "later", 1)
        discard = self.track(3, (18, 18.25), (0, 0, 1), "noise", 1)
        tracks = [later, same_shot_other, discard, first]
        expected = summarize(tracks, 20)
        actual, tiles = summarize_cuda(tracks, 20, batch=2)
        self.assertEqual(tiles, 2)
        self.assertEqual(actual, expected)
        self.assertEqual(actual[0]["ranges"], [[0, 5], [8, 8.25]])
        self.assertEqual(actual[1]["ranges"], [[2, 5.5]])

    def test_empty_tracks_do_not_produce_an_identity(self):
        from mini_agent.video.person_index_gpu import summarize_cuda
        self.assertEqual(summarize_cuda([], 10), ([], 0))


if __name__ == "__main__":
    unittest.main()
