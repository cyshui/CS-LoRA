import torch


def _extract_scores(outputs: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(outputs):
        return outputs.squeeze(-1).reshape(-1).float()
    if hasattr(outputs, "logits"):
        return outputs.logits.squeeze(-1).reshape(-1).float()
    if isinstance(outputs, dict) and "logits" in outputs:
        return outputs["logits"].squeeze(-1).reshape(-1).float()
    raise TypeError("outputs must be a tensor, dict with 'logits', or object with .logits")


def _pairwise_fidelity_term(p_gt: torch.Tensor, p_hat: torch.Tensor, eps: float) -> torch.Tensor:
    fidelity_loss = 1.0 - torch.sqrt(p_gt * p_hat + eps) - torch.sqrt(
        (1.0 - p_gt) * (1.0 - p_hat) + eps
    )
    return fidelity_loss.mean()

class PLCCFidelityLoss:

    def __init__(self, eps: float = 1e-8):
        self.eps = eps

    def __call__(self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, **kwargs):
        del num_items_in_batch, loss_scale, kwargs

        scores = _extract_scores(outputs)
        mos = labels.to(scores.dtype).reshape(-1)

        n = scores.numel()
        if n < 2:
            return scores.sum() * 0.0

        eps = self.eps

        scores_centered = scores - scores.mean()
        mos_centered = mos - mos.mean()

        cov = (scores_centered * mos_centered).mean()
        scores_var = (scores_centered ** 2).mean()
        mos_var = (mos_centered ** 2).mean()

        corr = cov / (torch.sqrt(scores_var * mos_var) + eps)
        corr = corr.clamp(-1.0, 1.0)
        plcc_loss = 1.0 - corr

        pair_i, pair_j = torch.triu_indices(n, n, offset=1, device=scores.device)
        p_gt = 0.5 * (torch.sign(mos[pair_i] - mos[pair_j]) + 1.0)

        diff = scores[pair_i] - scores[pair_j]
        p_hat = 0.5 * (1.0 + torch.erf(diff / 2.0))
        p_hat = p_hat.clamp(eps, 1.0 - eps)
        fidelity_loss = _pairwise_fidelity_term(p_gt, p_hat, eps)
        return plcc_loss + fidelity_loss
