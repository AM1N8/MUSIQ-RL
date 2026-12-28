"""Neural networks shared by the agents.

The original project gave its networks one output per song, which cannot generalise across
20,000 tracks. Here the track is an *input*: ``CandidateScorer`` maps (session, track) to a
number, so what is learned about one song transfers to every song like it, and the catalog or
slate can change size without retraining.
"""

from __future__ import annotations

from itertools import pairwise

import torch
from torch import Tensor, nn

from musiq.agents.features import EVENT_DIM, RECENT, SUMMARY_DIM, Featurizer
from musiq.config import NetworkConfig


def mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(pairwise(sizes)):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers += [nn.LayerNorm(b), nn.ReLU()]
    return nn.Sequential(*layers)


class SessionEncoder(nn.Module):
    """Session state -> vector. The recent events are flattened, or attended over."""

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        self.kind = config.history_encoder
        if self.kind == "transformer":
            width = config.state_dim
            self.embed_event = nn.Linear(EVENT_DIM, width)
            self.position = nn.Parameter(torch.randn(RECENT + 1, width) * 0.02)
            self.start = nn.Parameter(torch.randn(width) * 0.02)
            layer = nn.TransformerEncoderLayer(
                width, config.heads, 2 * width, dropout=0.0, batch_first=True, norm_first=True
            )
            self.attend = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
            history = width
        else:
            history = RECENT * EVENT_DIM
        self.net = mlp([SUMMARY_DIM + history, config.hidden, config.state_dim])

    def forward(self, state: Tensor) -> Tensor:
        summary, events = state[:, :SUMMARY_DIM], state[:, SUMMARY_DIM:]
        if self.kind == "transformer":
            events = events.view(-1, RECENT, EVENT_DIM)
            empty = events[..., -1] == 0
            tokens = torch.cat(
                [self.start.expand(len(state), 1, -1), self.embed_event(events)], dim=1
            )
            # The start token is never masked, so an empty history is still well defined.
            mask = torch.cat([torch.zeros_like(empty[:, :1]), empty], dim=1)
            events = self.attend(tokens + self.position, src_key_padding_mask=mask)[:, 0]
        return self.net(torch.cat([summary, events], dim=1))


class CandidateScorer(nn.Module):
    """(session, candidates) -> one number per candidate.

    With ``dueling`` the output is ``V(s) + A(s, a) - mean_a A(s, a)`` over the slate.
    """

    def __init__(self, config: NetworkConfig, dueling: bool = False) -> None:
        super().__init__()
        self.encoder = SessionEncoder(config)
        # A linear layer on [session, item] is the sum of one on each part. Computing the
        # session's share once per slate, not once per candidate, halves the training time.
        self.from_session = nn.Linear(config.state_dim, config.hidden)
        self.from_item = nn.Linear(Featurizer.item_dim, config.hidden, bias=False)
        self.score = nn.Sequential(
            nn.LayerNorm(config.hidden),
            nn.ReLU(),
            nn.Linear(config.hidden, config.hidden // 2),
            nn.ReLU(),
            nn.Linear(config.hidden // 2, 1),
        )
        self.value = mlp([config.state_dim, config.hidden // 2, 1]) if dueling else None

    def forward(self, state: Tensor, items: Tensor) -> Tensor:
        encoded = self.encoder(state)
        joint = self.from_session(encoded)[:, None] + self.from_item(items)
        scores = self.score(joint).squeeze(-1)
        if self.value is not None:
            scores = self.value(encoded) + scores - scores.mean(dim=1, keepdim=True)
        return scores


class StateValue(nn.Module):
    """Session -> V(s)."""

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        self.encoder = SessionEncoder(config)
        self.head = mlp([config.state_dim, config.hidden // 2, 1])

    def forward(self, state: Tensor) -> Tensor:
        return self.head(self.encoder(state)).squeeze(-1)


class GaussianPolicy(nn.Module):
    """Tanh-squashed Gaussian over the track embedding space (SAC)."""

    def __init__(self, config: NetworkConfig, action_dim: int) -> None:
        super().__init__()
        self.encoder = SessionEncoder(config)
        self.head = mlp([config.state_dim, config.hidden, 2 * action_dim])

    def forward(self, state: Tensor) -> tuple[Tensor, Tensor]:
        mean, log_std = self.head(self.encoder(state)).chunk(2, dim=-1)
        return mean, log_std.clamp(-5, 1)

    def sample(self, state: Tensor, generator: torch.Generator) -> tuple[Tensor, Tensor]:
        """Reparameterised sample and its log-probability."""
        mean, log_std = self(state)
        noise = torch.randn(mean.shape, generator=generator)
        raw = mean + log_std.exp() * noise
        log_prob = -0.5 * noise**2 - log_std - 0.5 * torch.log(torch.tensor(2 * torch.pi))
        # Numerically stable log(1 - tanh(x)^2).
        squash = 2 * (torch.log(torch.tensor(2.0)) - raw - nn.functional.softplus(-2 * raw))
        return torch.tanh(raw), (log_prob - squash).sum(-1)


class ActionValue(nn.Module):
    """(session, proto-track) -> Q (SAC critic)."""

    def __init__(self, config: NetworkConfig, action_dim: int) -> None:
        super().__init__()
        self.encoder = SessionEncoder(config)
        self.head = mlp([config.state_dim + action_dim, config.hidden, config.hidden, 1])

    def forward(self, state: Tensor, action: Tensor) -> Tensor:
        return self.head(torch.cat([self.encoder(state), action], dim=-1)).squeeze(-1)
