"""CPU diagnostics for a single aligned FOA original/reconstruction pair."""
import torch

from ..losses.foa_spatial import FOAVirtualMicLoss, PAIRS
from ..losses.auraloss import MultiResolutionSTFTLoss


class FOASampleMetrics:
    def __init__(self, sample_rate, spectral_config=None, min_energy=1e-8, eps=1e-10):
        self.min_energy = min_energy
        self.eps = eps
        self.mics = FOAVirtualMicLoss(MultiResolutionSTFTLoss(
            sample_rate=sample_rate, **(spectral_config or {})))

    @torch.no_grad()
    def __call__(self, original, reconstructed, ref, pred):
        # Match foa_report's estimator and exclude regions where either energy
        # is too low to make a diffuseness estimate meaningful.
        valid = (ref["energy"] > self.min_energy) & (pred["energy"] > self.min_energy)
        def diffuse(features):
            norm = torch.linalg.vector_norm(features["intensity"], dim=1)
            return (1 - norm / (features["energy"] + self.eps)).clamp(0, 1)
        ref_diff, pred_diff = diffuse(ref), diffuse(pred)
        metrics = {
            "diffuseness_abs_error": (ref_diff - pred_diff).abs()[valid].mean().item() if valid.any() else None,
            "diffuseness_original_mean": ref_diff[valid].mean().item() if valid.any() else None,
            "diffuseness_reconstruction_mean": pred_diff[valid].mean().item() if valid.any() else None,
            "diffuseness_comparable_regions": valid.sum().item(),
        }
        names = ("w_y", "w_z", "w_x", "y_z", "y_x", "z_x")
        for index, ((i, j), name) in enumerate(zip(PAIRS, names)):
            # Mask only by the reference so dropped reconstructed energy isn't
            # silently rewarded. The stabilized reconstruction coherence is 0.
            mask = ((ref["channel_energy"][:, i] > self.min_energy) &
                    (ref["channel_energy"][:, j] > self.min_energy))
            difference = (ref["coherence"][:, index] - pred["coherence"][:, index]).abs()
            metrics[f"coherence_{name}_abs_error"] = difference[mask].mean().item() if mask.any() else None
            metrics[f"coherence_{name}_regions"] = mask.sum().item()
        # Evaluate directions individually so scores describe each virtual mic;
        # this need not average to the jointly reduced training loss.
        for index, name in enumerate(("pos_x", "neg_x", "pos_y", "neg_y", "pos_z", "neg_z")):
            weights = self.mics.D[index:index + 1]
            source = torch.einsum("nc,bct->bnt", weights, original.float())
            decoded = torch.einsum("nc,bct->bnt", weights, reconstructed.float())
            value = self.mics.mrstft(decoded, source).item()
            metrics[f"virtual_mic_{name}_mrstft"] = value if torch.isfinite(torch.tensor(value)) else None
        return metrics
