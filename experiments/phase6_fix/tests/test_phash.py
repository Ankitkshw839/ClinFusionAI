"""
Unit tests for perceptual hash (pHash) Hamming distance calculation.
Verifies that uint8 underflow bugs cannot occur and Hamming distance is exact in [0, 64].
"""

import unittest
import numpy as np
from PIL import Image


def compute_phash_array(arr: np.ndarray) -> np.ndarray:
    """Compute 64-bit DCT pHash as int32 array of {0, 1}."""
    from scipy.fft import dct
    d = dct(dct(arr.astype(np.float32), axis=0, norm="ortho"), axis=1, norm="ortho")
    low = d[:8, :8].flatten()
    med = np.median(low[1:])
    return (low > med).astype(np.int32)


def phash_hamming_distance(h1: np.ndarray, h2: np.ndarray) -> int:
    """Exact Hamming distance between two binary hash vectors, safe against uint8 underflow."""
    a = np.asarray(h1, dtype=np.int32)
    b = np.asarray(h2, dtype=np.int32)
    return int(np.sum(a != b))


def pairwise_phash_hamming(hashes_a: np.ndarray, hashes_b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distance matrix [N, M] cast to int32."""
    a = np.asarray(hashes_a, dtype=np.int32)
    b = np.asarray(hashes_b, dtype=np.int32)
    return (a[:, None, :] != b[None, :, :]).sum(axis=2, dtype=np.int32)


class TestPHashHamming(unittest.TestCase):
    def test_identical_hashes(self):
        h = np.array([0, 1, 0, 1] * 16, dtype=np.uint8)
        self.assertEqual(phash_hamming_distance(h, h), 0)

    def test_single_bit_flip_no_uint8_underflow(self):
        # Regression test: uint8(0) - uint8(1) == 255 in numpy if not cast/compared with !=
        h1 = np.zeros(64, dtype=np.uint8)
        h2 = np.zeros(64, dtype=np.uint8)
        h2[0] = 1
        self.assertEqual(phash_hamming_distance(h1, h2), 1)
        mat = pairwise_phash_hamming(h1[None, :], h2[None, :])
        self.assertEqual(int(mat[0, 0]), 1)

    def test_opposite_hashes(self):
        h1 = np.zeros(64, dtype=np.uint8)
        h2 = np.ones(64, dtype=np.uint8)
        self.assertEqual(phash_hamming_distance(h1, h2), 64)

    def test_image_near_duplicate_detection(self):
        rng = np.random.RandomState(42)
        base = rng.randint(0, 256, size=(32, 32), dtype=np.uint8)
        noisy = np.clip(base.astype(np.int32) + rng.randint(-3, 4, size=(32, 32)), 0, 255).astype(np.uint8)
        h_base = compute_phash_array(base)
        h_noisy = compute_phash_array(noisy)
        dist = phash_hamming_distance(h_base, h_noisy)
        self.assertGreaterEqual(dist, 0)
        self.assertLessEqual(dist, 8)


if __name__ == "__main__":
    unittest.main()
