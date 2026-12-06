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