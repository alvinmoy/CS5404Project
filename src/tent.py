import copy

import torch
import torch.nn as nn


def entropy(logits: torch.Tensor) -> torch.Tensor:
    log_probs = logits.log_softmax(dim=1)
    return -(log_probs.exp() * log_probs).sum(dim=1)


def _bn_layers(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def configure_model(model: nn.Module, train_affine: bool = True) -> nn.Module:
    model.train()
    model.requires_grad_(False)
    for m in _bn_layers(model):
        m.requires_grad_(train_affine)
        m.track_running_stats = False
        m.running_mean = None
        m.running_var = None
    return model


def collect_params(model: nn.Module):
    return [p for m in _bn_layers(model) for p in (m.weight, m.bias) if p is not None]


class Tent(nn.Module):

    def __init__(self, model, optimizer, reset_policy="none", period=100,
                 ema_momentum=0.9, threshold=1.5, warmup=5):
        super().__init__()
        assert reset_policy in ("none", "periodic", "entropy")
        self.model = model
        self.optimizer = optimizer
        self.reset_policy = reset_policy
        self.period = period
        self.ema_momentum = ema_momentum
        self.threshold = threshold
        self.warmup = warmup
        self._model_state = copy.deepcopy(model.state_dict())
        self._opt_state = copy.deepcopy(optimizer.state_dict())
        self._steps_since_reset = 0
        self._ema = None
        self.num_resets = 0

    def reset(self):
        self.model.load_state_dict(self._model_state, strict=True)
        self.optimizer.load_state_dict(self._opt_state)
        self._steps_since_reset = 0
        self._ema = None

    def _should_reset(self, batch_entropy: float) -> bool:
        if self.reset_policy == "periodic":
            return self._steps_since_reset >= self.period
        if self.reset_policy == "entropy":
            if self._ema is None:
                return False
            return (self._steps_since_reset >= self.warmup
                    and batch_entropy > self.threshold * self._ema)
        return False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        loss = entropy(logits).mean()
        batch_entropy = loss.item()
        if self._should_reset(batch_entropy):
            self.reset()
            self.num_resets += 1
            logits = self.model(x)
            loss = entropy(logits).mean()
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()

        self._steps_since_reset += 1
        if self._ema is None:
            self._ema = batch_entropy
        else:
            self._ema = self.ema_momentum * self._ema + (1 - self.ema_momentum) * batch_entropy
        return logits.detach()


def setup_tent(model: nn.Module, lr: float = 1e-3, **reset_kwargs) -> Tent:
    model = configure_model(model, train_affine=True)
    optimizer = torch.optim.Adam(collect_params(model), lr=lr, betas=(0.9, 0.999))
    return Tent(model, optimizer, **reset_kwargs)


def setup_bn_adapt(model: nn.Module) -> nn.Module:
    return configure_model(model, train_affine=False)
