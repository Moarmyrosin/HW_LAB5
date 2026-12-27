import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from lab5.data import Post
from lab5.encode import DIMS, REQUIRED, fingerprint, load_features, model_path, views


class EncoderTests(unittest.TestCase):
    def test_offline_rejects_partial_models_and_corrupt_weights(self):
        with tempfile.TemporaryDirectory() as temp, patch("huggingface_hub.snapshot_download") as fetch:
            path = Path(temp) / "clip"
            path.mkdir()
            (path / "pytorch_model.bin").write_bytes(b"corrupt")
            with self.assertRaisesRegex(FileNotFoundError, "preprocessor_config"):
                model_path("clip", Path(temp), offline=True)
            for filename in REQUIRED["clip"]:
                (path / filename).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                model_path("clip", Path(temp), offline=True)
            fetch.assert_not_called()

    def test_online_repair_fetches_only_missing_files(self):
        with tempfile.TemporaryDirectory() as temp, patch("huggingface_hub.snapshot_download") as fetch:
            path = Path(temp) / "twitter"
            path.mkdir()
            for name in (*REQUIRED["twitter"], "pytorch_model.bin"):
                if name != "merges.txt":
                    (path / name).write_bytes(b"fixture")
            with self.assertRaises(FileNotFoundError):
                model_path("twitter", Path(temp))
            self.assertEqual(fetch.call_args.kwargs["allow_patterns"], ["merges.txt"])

    def test_pad_and_rgb(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "gray.jpg"
            Image.new("L", (100, 50), 255).save(path)
            center, padded = views(path)
            self.assertEqual(center.mode, "RGB")
            self.assertEqual(padded.size, (224, 224))
            self.assertEqual(padded.getpixel((0, 0)), (123, 117, 104))
            self.assertEqual(padded.getpixel((0, 112)), (255, 255, 255))

    def test_cache_requires_aligned_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "features.npz"
            posts = [Post(str(i), "null", "text", Path(), str(i), "utf8") for i in range(2)]
            arrays = {k: np.zeros((2, d)) for k, d in DIMS.items()}
            np.savez(path, fingerprint=fingerprint(posts), **arrays)
            self.assertEqual(load_features(posts, path)["center"].shape, (2, 512))
            with self.assertRaises(ValueError):
                load_features(posts[::-1], path)
            with self.assertRaises(ValueError):
                load_features([posts[0], replace(posts[1], text="changed")], path)
