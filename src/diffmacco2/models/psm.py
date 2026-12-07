import torch
from torch import nn
from torch.nn import functional as F


class PSM(nn.Module):
    def __init__(self, scale_init=1.0, bias_init=0.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))
        self.bias = nn.Parameter(torch.tensor(float(bias_init)))

    def forward(self, phrases, superpatches, valid, tau):
        if tau <= 0 or not torch.isfinite(torch.tensor(tau)):
            raise ValueError("Invalid Gumbel temperature")
        if not valid.any(dim=1).all():
            raise ValueError("Zero valid phrases")
        if not torch.isfinite(phrases).all() or not torch.isfinite(superpatches).all():
            raise FloatingPointError("Nonfinite PSM input")
        similarity = F.normalize(phrases, dim=-1) @ F.normalize(superpatches, dim=-1).transpose(1, 2)
        salience = similarity.sum(-1).masked_fill(~valid, -torch.inf).softmax(dim=1)
        relevance = (salience.unsqueeze(-1) * similarity).sum(dim=1)
        logits = self.scale * relevance + self.bias
        # logsigmoid is stable log([p,1-p]); no log(0).
        log_q = torch.stack((F.logsigmoid(logits), F.logsigmoid(-logits)), dim=-1)
        mask = F.gumbel_softmax(log_q, tau=tau, hard=True, dim=-1)[..., 0]
        return {"similarity": similarity, "salience": salience,
                "probability": logits.sigmoid(), "mask": mask}
