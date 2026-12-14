"""
Phase D5: Production-Ready Pre-Classifier & Pre-LLM Safety Gate
Integrates the class-conditional Mahalanobis OOD gate (D1/D2) with Config D low-confidence abstention (D5).
Can be dropped in front of ClinFusionBackendPipeline.predict_and_report().
"""

import numpy as np
import torch
import torch.nn.functional as F

OOD_ABSTENTION_MSG = "Outside validated population: no diagnosis generated."
CONF_ABSTENTION_MSG = (
    "Low diagnostic confidence: abstaining from automated diagnosis. "
    "RESEARCH PROTOTYPE ONLY: NOT FOR CLINICAL USE."
)


class SafeClinFusionGate:
    """
    Two-stage safety gate placed BEFORE classification output and LLM report generation:
      1. Mahalanobis OOD Gate: if min_c Mahalanobis(emb, mu_c, Sigma^-1) > tau_ood,
         immediately abort classification & LLM report generation and return OOD_ABSTENTION_MSG.
      2. Config D Confidence Gate: if max_c softmax(logits / T) < tau_conf,
         abstain from automated diagnosis and skip LLM diagnostic claims.
    """

    def __init__(self, gate_npz_path: str, temperature: float = 1.0, conf_threshold: float = 0.60):
        data = np.load(gate_npz_path)
        self.means = {
            0: data["means_0"].astype(np.float64),
            1: data["means_1"].astype(np.float64),
            2: data["means_2"].astype(np.float64),
        }
        self.precision = data["precision"].astype(np.float64)
        self.ood_threshold = float(data["threshold"])
        self.temperature = float(temperature)
        self.conf_threshold = float(conf_threshold)

    def mahalanobis_distance(self, emb_norm: np.ndarray) -> float:
        x = emb_norm.astype(np.float64).reshape(1, -1)
        dists = []
        for _, mu in self.means.items():
            diff = x - mu[None, :]
            md_sq = float(np.einsum("ij,jk,ik->i", diff, self.precision, diff)[0])
            dists.append(np.sqrt(max(0.0, md_sq)))
        return min(dists)

    @torch.no_grad()
    def gate_and_classify(self, model: torch.nn.Module, input_tensor: torch.Tensor, class_names=None):
        if class_names is None:
            class_names = ["Normal", "Non-COVID Pneumonia", "COVID-19"]
        model.eval()
        feat = model.forward_features(input_tensor)
        emb = model.forward_head(feat, pre_logits=True)
        emb_norm = (emb / (torch.norm(emb, p=2, dim=1, keepdim=True) + 1e-10)).cpu().numpy()[0]

        md = self.mahalanobis_distance(emb_norm)
        if md > self.ood_threshold:
            return {
                "status": "OOD_ABSTAIN",
                "abstained": True,
                "skip_llm_report": True,
                "mahalanobis_distance": md,
                "ood_threshold": self.ood_threshold,
                "predicted_class": None,
                "confidence": None,
                "message": OOD_ABSTENTION_MSG,
            }

        logits = model.forward_head(feat, pre_logits=False) / self.temperature
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        pred_id = int(np.argmax(probs))
        max_conf = float(probs[pred_id])

        if max_conf < self.conf_threshold:
            return {
                "status": "CONF_ABSTAIN",
                "abstained": True,
                "skip_llm_report": True,
                "mahalanobis_distance": md,
                "ood_threshold": self.ood_threshold,
                "predicted_class": class_names[pred_id],
                "confidence": max_conf,
                "message": CONF_ABSTENTION_MSG,
            }

        return {
            "status": "ACCEPT",
            "abstained": False,
            "skip_llm_report": False,
            "mahalanobis_distance": md,
            "ood_threshold": self.ood_threshold,
            "predicted_class": class_names[pred_id],
            "confidence": max_conf,
            "probs": probs.tolist(),
            "message": None,
        }
