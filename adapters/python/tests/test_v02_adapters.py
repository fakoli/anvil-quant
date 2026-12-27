"""Unit tests for v0.2 Python adapters (GGUF Q4_0 roundtrip, fail-closed guards)."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ADAPTER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADAPTER_DIR))

import export_model  # noqa: E402
import verify_exports  # noqa: E402


class TestV02Adapters(unittest.TestCase):
    def test_q4_0_block_roundtrip_accuracy(self) -> None:
        try:
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("numpy/torch unavailable")

        rng = np.random.default_rng(7)
        src = rng.normal(0.0, 0.2, size=(64, 64)).astype(np.float32)
        blob = export_model._pack_q4_0_blocks(src, np)
        self.assertEqual(len(blob), (src.size // 32) * 18)

        raw = np.frombuffer(blob, dtype=np.uint8).reshape(-1, 18)
        scales = raw[:, :2].copy().view(np.float16).astype(np.float32)
        packed = raw[:, 2:]
        lo = (packed & 0xF).astype(np.float32) - 8.0
        hi = ((packed >> 4) & 0xF).astype(np.float32) - 8.0
        decoded = (np.concatenate([lo, hi], axis=1) * scales).reshape(src.shape)

        sig = float(np.sum(src * src))
        noise = float(np.sum((src - decoded) ** 2))
        sqnr = 10.0 * math.log10(sig / noise)
        self.assertGreater(sqnr, 16.0)
        self.assertTrue(torch.isfinite(torch.from_numpy(decoded)).all())

    def test_gguf_native_rejects_unsupported_bits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                export_model._export_gguf_native(Path(tmp), Path(tmp), bits=3)
            self.assertIn("--bits 4 (Q4_0)", str(ctx.exception))

    def test_verify_exports_fails_closed_on_missing_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = subprocess.run(
                [
                    sys.executable,
                    str(ADAPTER_DIR / "verify_exports.py"),
                    "--teacher",
                    str(Path(tmp) / "teacher"),
                    "--exported",
                    str(Path(tmp) / "missing"),
                    "--target",
                    "nvfp4",
                    "--device",
                    "cpu",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn('"passed": false', res.stdout)

    def test_verify_exports_q4_0_decoder_matches_encoder(self) -> None:
        try:
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("numpy/torch unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Verify _decode_gguf_v3 handles ggml_type=2 (Q4_0).
            import struct
            w = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(2, 32)
            blob = export_model._pack_q4_0_blocks(w, np)
            gguf = tdir / "tiny-q4_0.gguf"
            with gguf.open("wb") as fh:
                fh.write(b"GGUF")
                fh.write(struct.pack("<IQQ", 3, 1, 0))
                tname = b"w.weight"
                fh.write(struct.pack("<Q", len(tname)) + tname)
                fh.write(struct.pack("<IQQ", 2, 32, 2))
                fh.write(struct.pack("<IQ", 2, 0))
                pad = (32 - (fh.tell() % 32)) % 32
                fh.write(b"\x00" * pad)
                fh.write(blob)
            decoded = verify_exports._decode_gguf_v3(gguf, torch, np)
            self.assertIn("w.weight", decoded)
            self.assertEqual(tuple(decoded["w.weight"].shape), (2, 32))
            self.assertLess(float(np.max(np.abs(decoded["w.weight"].numpy() - w))), 0.25)


if __name__ == "__main__":
    unittest.main()
