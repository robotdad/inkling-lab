"""Small CPU tests. Run with Python 3.12 and numpy installed."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from compare import compare
from fetch import digest


class SmokeTests(unittest.TestCase):
    def test_file_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample"
            path.write_bytes(b"hello")
            self.assertEqual(digest(path, True), hashlib.sha256(b"hello").hexdigest())
            self.assertEqual(
                digest(path, False), hashlib.sha1(b"blob 5\x00hello").hexdigest()
            )

    def test_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {"revision": "R", "checks": [{"ids_sha256": "same"}]}
            values = np.ones((4, 256, 2304), dtype="f")
            for i, key in enumerate(("mlx", "cuda")):
                (root / f"qualification-{key}.json").write_text(json.dumps(data))
                np.save(root / f"synthetic-{key}.npy", values * (i + 1))
            self.assertEqual(compare(root)["pass3"]["minimum_cosine"], 1.0)
            values[2, 7] *= -1
            np.save(root / "synthetic-cuda.npy", values)
            self.assertEqual(compare(root)["pass3"]["minimum_cosine"], -1.0)
            self.assertEqual(compare(root)["pass1"]["minimum_cosine"], 1.0)
            for bad in (0, np.nan):
                values[2, 7] = bad
                np.save(root / "synthetic-cuda.npy", values)
                with self.assertRaisesRegex(ValueError, "Zero length|Non-finite"):
                    compare(root)
            np.save(root / "synthetic-cuda.npy", values[:2])
            with self.assertRaisesRegex(ValueError, "shape"):
                compare(root)
            data["checks"][0]["ids_sha256"] = "other"
            (root / "qualification-mlx.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Different"):
                compare(root)
            data.update(revision="other", checks=[{"ids_sha256": "same"}])
            (root / "qualification-mlx.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Different"):
                compare(root)


if __name__ == "__main__":
    unittest.main()
