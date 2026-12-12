"""
ClinFusionAI — Unit Tests for Mathematical Formulations
Verifies the mathematical and algebraic formulations documented in CF-DOC-MATH-01:
1. Swin-Tiny feature dimensions, patch partitioning, and hierarchical stages
2. L2 normalization and epsilon floor stability
3. FAISS Inner Product similarity theorem (exact algebraic equivalence to Cosine Similarity)
4. Monotonic equivalence between Inner Product on S^{D-1} and Squared Euclidean Distance
5. BM25, MiniLM mean pooling, and Reciprocal Rank Fusion (RRF) mechanics
"""

import math
import unittest
import numpy as np
import torch

class TestMathematicalFormulations(unittest.TestCase):

    def test_swin_tiny_patch_and_stage_geometry(self):
        H, W, C = 224, 224, 3
        P = 4
        C0 = 96

        # 1. Patch tokens
        num_patches = (H // P) * (W // P)
        self.assertEqual(num_patches, 3136)
        patch_dim = P * P * C
        self.assertEqual(patch_dim, 48)

        # 2. Stage dimensions: (H_i, W_i, C_i)
        stage_resolutions = [
            (H // 4, W // 4, C0),             # Stage 1: 56x56, 96
            (H // 8, W // 8, C0 * 2),         # Stage 2: 28x28, 192
            (H // 16, W // 16, C0 * 4),       # Stage 3: 14x14, 384
            (H // 32, W // 32, C0 * 8)        # Stage 4: 7x7, 768
        ]

        self.assertEqual(stage_resolutions[0], (56, 56, 96))
        self.assertEqual(stage_resolutions[1], (28, 28, 192))
        self.assertEqual(stage_resolutions[2], (14, 14, 384))
        self.assertEqual(stage_resolutions[3], (7, 7, 768))

        # 3. Global spatial average pooling over Stage 4 tokens (7x7 = 49)
        mock_stage4_tokens = torch.randn(1, 49, 768)
        pooled = mock_stage4_tokens.mean(dim=1)  # shape (1, 768)
        self.assertEqual(pooled.shape, (1, 768))

    def test_l2_normalization_and_stability(self):
        rng = np.random.default_rng(42)
        v = rng.standard_normal(768)

        # Unit norm
        norm = np.linalg.norm(v)
        v_norm = v / np.maximum(norm, 1e-12)
        self.assertAlmostEqual(np.linalg.norm(v_norm), 1.0, places=6)

        # Zero vector stability
        v_zero = np.zeros(768)
        norm_zero = np.linalg.norm(v_zero)
        v_zero_norm = v_zero / np.maximum(norm_zero, 1e-12)
        self.assertFalse(np.isnan(v_zero_norm).any())
        self.assertEqual(np.linalg.norm(v_zero_norm), 0.0)

    def test_faiss_inner_product_cosine_equivalence(self):
        """
        Theorem Test:
        S_IP(u_norm, v_norm) == S_cos(u, v) for any non-zero vectors u, v.
        """
        rng = np.random.default_rng(123)
        for _ in range(50):
            dim = 768
            u = rng.standard_normal(dim) * 15.3 + 2.1
            v = rng.standard_normal(dim) * 8.7 - 4.5

            # Standard Cosine Similarity definition
            cos_sim = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))

            # L2 normalized vectors
            u_norm = u / np.linalg.norm(u)
            v_norm = v / np.linalg.norm(v)

            # FAISS IndexFlatIP inner product
            ip_sim = np.dot(u_norm, v_norm)

            self.assertAlmostEqual(ip_sim, cos_sim, places=6)

    def test_inner_product_to_squared_euclidean_distance(self):
        """
        Theorem Test:
        d_E^2(u_norm, v_norm) == 2 * (1 - S_cos(u, v))
        """
        rng = np.random.default_rng(456)
        for _ in range(50):
            u = rng.standard_normal(1024)
            v = rng.standard_normal(1024)

            u_norm = u / np.linalg.norm(u)
            v_norm = v / np.linalg.norm(v)

            # Direct Euclidean distance squared
            d_sq = np.sum((u_norm - v_norm) ** 2)

            # Inner product formula
            ip = np.dot(u_norm, v_norm)
            d_sq_from_ip = 2.0 * (1.0 - ip)

            self.assertAlmostEqual(d_sq, d_sq_from_ip, places=6)

    def test_text_vectorization_mean_pooling(self):
        """
        Verifies Sentence-Transformers attention-weighted mean pooling formula:
        e = sum(m_k * h_k) / sum(m_k)
        """
        batch_size = 2
        seq_len = 5
        hidden_dim = 384

        h = torch.randn(batch_size, seq_len, hidden_dim)
        # Attention mask with padding: sample 0 has 4 valid tokens, sample 1 has 3 valid tokens
        mask = torch.tensor([
            [1, 1, 1, 1, 0],
            [1, 1, 1, 0, 0]
        ], dtype=torch.float32)

        # Expand mask for elementwise multiplication
        expanded_mask = mask.unsqueeze(-1).expand_as(h)
        sum_embeddings = torch.sum(h * expanded_mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1, keepdim=True), min=1e-9)
        mean_pooled = sum_embeddings / sum_mask

        # Manual check sample 0
        manual_sample_0 = h[0, :4, :].mean(dim=0)
        self.assertTrue(torch.allclose(mean_pooled[0], manual_sample_0, atol=1e-6))

        # Manual check sample 1
        manual_sample_1 = h[1, :3, :].mean(dim=0)
        self.assertTrue(torch.allclose(mean_pooled[1], manual_sample_1, atol=1e-6))

    def test_reciprocal_rank_fusion(self):
        """
        Verifies RRF scoring: Score = 1/(k + R_lex) + 1/(k + R_dense)
        """
        k = 60
        r_lex = 1
        r_dense = 3

        expected_score = (1.0 / (60 + 1)) + (1.0 / (60 + 3))
        calculated_score = (1.0 / 61) + (1.0 / 63)
        self.assertAlmostEqual(expected_score, calculated_score, places=9)

        # Higher rank (smaller rank integer) must strictly yield higher RRF score
        score_top = (1.0 / (k + 1)) + (1.0 / (k + 1))
        score_low = (1.0 / (k + 10)) + (1.0 / (k + 10))
        self.assertGreater(score_top, score_low)

if __name__ == "__main__":
    unittest.main()
