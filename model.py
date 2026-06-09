"""
model.py — Actor and Critic networks for MADDPG Tennis.

Actor  : local observation  → action (deterministic policy)
Critic : full state (both agents) + all actions → Q-value  (centralised)

References
----------
Lowe et al., "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive
Environments", NeurIPS 2017.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _fanin_init(layer: nn.Linear):
    """Initialise weights ±1/√fan_in."""
    fan_in = layer.weight.data.size()[0]
    lim = 1.0 / np.sqrt(fan_in)
    layer.weight.data.uniform_(-lim, lim)
    layer.bias.data.uniform_(-lim, lim)


class Actor(nn.Module):
    """
    Deterministic policy network: local_state → action ∈ [−1, 1]^action_size.

    Each agent has its own Actor but the architecture is identical.

    Parameters
    ----------
    state_size  : int – local observation size (24 for Tennis)
    action_size : int – action dimensions (2 for Tennis)
    seed        : int – random seed
    fc1_units   : int – first hidden layer size (default 256)
    fc2_units   : int – second hidden layer size (default 128)
    """

    def __init__(self, state_size: int, action_size: int, seed: int = 0,
                 fc1_units: int = 256, fc2_units: int = 128):
        super(Actor, self).__init__()
        self.seed = torch.manual_seed(seed)

        self.bn0 = nn.BatchNorm1d(state_size)
        self.fc1 = nn.Linear(state_size, fc1_units)
        self.bn1 = nn.BatchNorm1d(fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.fc3 = nn.Linear(fc2_units, action_size)

        self._init_weights()

    def _init_weights(self):
        _fanin_init(self.fc1)
        _fanin_init(self.fc2)
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)
        self.fc3.bias.data.uniform_(-3e-3, 3e-3)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """state: (batch, state_size) → (batch, action_size) ∈ [−1, 1]"""
        x = self.bn0(state)
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc3(x))


class Critic(nn.Module):
    """
    Centralised action-value function.

    Takes the full joint observation (both agents) and all agents' actions,
    following the MADDPG centralised-training / decentralised-execution paradigm.

    Input size: n_agents * state_size + n_agents * action_size

    Parameters
    ----------
    full_obs_size   : int – total obs size across all agents (e.g. 2*24 = 48)
    full_action_size: int – total action size across all agents (e.g. 2*2 = 4)
    seed            : int – random seed
    fc1_units       : int – first hidden layer size (default 256)
    fc2_units       : int – second hidden layer size (default 256)
    """

    def __init__(self, full_obs_size: int, full_action_size: int, seed: int = 0,
                 fc1_units: int = 256, fc2_units: int = 256):
        super(Critic, self).__init__()
        self.seed = torch.manual_seed(seed)

        self.bn0 = nn.BatchNorm1d(full_obs_size)
        self.fc1 = nn.Linear(full_obs_size, fc1_units)
        # actions injected after first layer
        self.fc2 = nn.Linear(fc1_units + full_action_size, fc2_units)
        self.fc3 = nn.Linear(fc2_units, 1)

        self._init_weights()

    def _init_weights(self):
        _fanin_init(self.fc1)
        _fanin_init(self.fc2)
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)
        self.fc3.bias.data.uniform_(-3e-3, 3e-3)

    def forward(self, full_obs: torch.Tensor,
                full_actions: torch.Tensor) -> torch.Tensor:
        """
        full_obs     : (batch, full_obs_size)    — all agents' states
        full_actions : (batch, full_action_size) — all agents' actions
        returns      : (batch, 1)
        """
        xs = self.bn0(full_obs)
        xs = F.relu(self.fc1(xs))
        x  = torch.cat([xs, full_actions], dim=1)
        x  = F.relu(self.fc2(x))
        return self.fc3(x)
