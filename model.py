import torch
import torch.nn as nn
from torch.distributions import Normal

class ActorCritic(nn.Module):
    """Actor-Critic neural network for continuous control (throttle & gimbal)."""

    def __init__(self, obs_dim: int = 9, act_dim: int = 2, hidden_dim: int = 128):
        super().__init__()

        # Actor network: maps observation -> mean action in [-1, 1]
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim)
        )

        # Learnable log standard deviation for exploration noise (one value per action)
        self.log_std = nn.Parameter(torch.zeros(act_dim, dtype=torch.float32))

        # Critic network: maps observation -> single scalar state value V(s)
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Return state value V(s) with shape (batch_size,)."""
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        """
        Sample an action (if action is None) or evaluate a given action.
        Returns: action, log_prob, entropy, value
        """

        mean = self.actor(obs)

        # Clamp log_std so standard deviation stays well-behaved (never 0 or exploding)
        std = torch.exp(torch.clamp(self.log_std, min=-2.5, max=1.0)).expand_as(mean)

        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()

        # Sum log_prob across action dimensions (throttle + gimbal)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)

        return action, log_prob, entropy, value