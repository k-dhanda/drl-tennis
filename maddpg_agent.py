"""
maddpg_agent.py — Multi-Agent DDPG for the Tennis environment.

Based on: Lowe et al., "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive
Environments", NeurIPS 2017.

Design
------
  Centralised training  : each agent's Critic sees full joint obs + all actions
  Decentralised execution: each agent's Actor uses only its local observation
  Single shared replay buffer storing full joint experience
"""

import copy
import random
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from model import Actor, Critic

# ── Hyperparameters ────────────────────────────────────────────────────────────
BUFFER_SIZE  = int(1e6)   # replay buffer
BATCH_SIZE   = 256        # mini-batch size
GAMMA        = 0.99       # discount factor
TAU          = 6e-2       # soft-update rate
LR_ACTOR     = 1e-3       # actor Adam lr
LR_CRITIC    = 1e-3       # critic Adam lr
WEIGHT_DECAY = 0.0        # critic L2 regularisation
UPDATE_EVERY = 2          # env steps between learning updates
UPDATE_TIMES = 1          # learning passes per trigger

# ── Device ─────────────────────────────────────────────────────────────────────
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

N_AGENTS = 2


# ══════════════════════════════════════════════════════════════════════════════
class MADDPG:
    """
    Multi-Agent DDPG — two cooperating Tennis agents.

    Parameters
    ----------
    state_size  : int – local obs per agent (24)
    action_size : int – actions per agent (2)
    seed        : int
    """

    def __init__(self, state_size: int, action_size: int, seed: int = 0):
        self.state_size     = state_size
        self.action_size    = action_size
        full_obs_size       = state_size  * N_AGENTS   # 48
        full_action_size    = action_size * N_AGENTS   # 4

        self.agents = [
            _DDPGAgent(state_size, action_size,
                       full_obs_size, full_action_size, seed + i)
            for i in range(N_AGENTS)
        ]
        self.memory  = _ReplayBuffer(BUFFER_SIZE, BATCH_SIZE, seed)
        self.t_step  = 0

    # ── Public interface ──────────────────────────────────────────────────────

    def step(self, states: np.ndarray, actions: np.ndarray,
             rewards: list, next_states: np.ndarray, dones: list):
        """
        Store joint experience; trigger learning.

        states, actions, next_states : shape (n_agents, dim)
        rewards, dones               : length n_agents
        """
        full_s  = states.flatten()       # (48,)
        full_ns = next_states.flatten()  # (48,)
        full_a  = actions.flatten()      # (4,)

        self.memory.add(full_s, full_a, rewards, full_ns, dones,
                        states, next_states)

        self.t_step += 1
        if self.t_step % UPDATE_EVERY == 0 and len(self.memory) >= BATCH_SIZE:
            for _ in range(UPDATE_TIMES):
                for agent_idx in range(N_AGENTS):
                    batch = self.memory.sample()
                    self._learn(batch, agent_idx)

    def act(self, states: np.ndarray, add_noise: bool = True) -> np.ndarray:
        """
        Returns actions for both agents.
        states : (n_agents, state_size)
        """
        return np.vstack([
            self.agents[i].act(states[i], add_noise)
            for i in range(N_AGENTS)
        ])

    def reset(self):
        for ag in self.agents: ag.noise.reset()

    # ── Learning ──────────────────────────────────────────────────────────────

    def _learn(self, batch, agent_idx: int):
        """
        Update agent `agent_idx` from a joint mini-batch.
        """
        (full_states, full_actions, rewards, full_next_states, dones,
         local_states, local_next_states) = batch

        agent  = self.agents[agent_idx]
        reward = rewards[:, agent_idx].unsqueeze(1)   # (batch, 1)
        done   = dones[:, agent_idx].unsqueeze(1)     # (batch, 1)

        # ── Critic update ──────────────────────────────────────────────────
        with torch.no_grad():
            # target next actions for ALL agents from their target actors
            next_full_actions = torch.cat([
                self.agents[j].actor_target(local_next_states[:, j, :])
                for j in range(N_AGENTS)
            ], dim=1)                                  # (batch, 4)
            Q_next    = agent.critic_target(full_next_states, next_full_actions)
            Q_targets = reward + GAMMA * Q_next * (1 - done)

        Q_expected  = agent.critic_local(full_states, full_actions)
        critic_loss = F.mse_loss(Q_expected, Q_targets)

        agent.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.critic_local.parameters(), 1.0)
        agent.critic_optimizer.step()

        # ── Actor update ───────────────────────────────────────────────────
        # Recompute full_actions with agent_idx's action from current actor
        pred_full_actions = full_actions.clone().detach()
        start = agent_idx * self.action_size
        end   = start + self.action_size
        pred_full_actions[:, start:end] = \
            agent.actor_local(local_states[:, agent_idx, :])

        actor_loss = -agent.critic_local(full_states, pred_full_actions).mean()

        agent.actor_optimizer.zero_grad()
        actor_loss.backward()
        agent.actor_optimizer.step()

        # ── Soft updates ───────────────────────────────────────────────────
        _soft_update(agent.critic_local, agent.critic_target, TAU)
        _soft_update(agent.actor_local,  agent.actor_target,  TAU)


# ══════════════════════════════════════════════════════════════════════════════
class _DDPGAgent:
    """
    Internal DDPG agent: local Actor + centralised Critic (each with target copy).
    """

    def __init__(self, state_size, action_size, full_obs_size,
                 full_action_size, seed):
        self.actor_local   = Actor(state_size, action_size, seed).to(device)
        self.actor_target  = Actor(state_size, action_size, seed).to(device)
        self.actor_optimizer = optim.Adam(
            self.actor_local.parameters(), lr=LR_ACTOR)

        self.critic_local   = Critic(full_obs_size, full_action_size,
                                     seed).to(device)
        self.critic_target  = Critic(full_obs_size, full_action_size,
                                     seed).to(device)
        self.critic_optimizer = optim.Adam(
            self.critic_local.parameters(), lr=LR_CRITIC,
            weight_decay=WEIGHT_DECAY)

        _hard_copy(self.actor_local,  self.actor_target)
        _hard_copy(self.critic_local, self.critic_target)

        self.noise = OUNoise(action_size, seed)

    def act(self, state: np.ndarray, add_noise: bool = True) -> np.ndarray:
        state_t = torch.from_numpy(state).float().unsqueeze(0).to(device)
        self.actor_local.eval()
        with torch.no_grad():
            action = self.actor_local(state_t).cpu().data.numpy().squeeze()
        self.actor_local.train()
        if add_noise:
            action += self.noise.sample()
        return np.clip(action, -1.0, 1.0).reshape(1, -1)


# ══════════════════════════════════════════════════════════════════════════════
def _soft_update(local_model, target_model, tau):
    for tp, lp in zip(target_model.parameters(), local_model.parameters()):
        tp.data.copy_(tau * lp.data + (1.0 - tau) * tp.data)


def _hard_copy(source, target):
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.copy_(sp.data)


# ══════════════════════════════════════════════════════════════════════════════
class OUNoise:
    """Ornstein-Uhlenbeck process for temporally correlated exploration noise."""

    def __init__(self, size, seed, mu=0.0, theta=0.15, sigma=0.10):
        self.mu    = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.size  = size
        np.random.seed(seed)
        self.reset()

    def reset(self):
        self.state = copy.copy(self.mu)

    def sample(self) -> np.ndarray:
        x  = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.random.randn(self.size)
        self.state = x + dx
        return self.state


# ══════════════════════════════════════════════════════════════════════════════
_Exp = namedtuple("Experience", [
    "full_states", "full_actions", "rewards",
    "full_next_states", "dones",
    "local_states", "local_next_states"
])


class _ReplayBuffer:
    """Shared replay buffer storing full joint experience."""

    def __init__(self, buffer_size, batch_size, seed=0):
        self.memory     = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        random.seed(seed)

    def add(self, full_states, full_actions, rewards,
            full_next_states, dones, local_states, local_next_states):
        """
        full_states      : (48,)
        full_actions     : (4,)
        rewards          : list[2]
        full_next_states : (48,)
        dones            : list[2]
        local_states     : (2, 24)
        local_next_states: (2, 24)
        """
        self.memory.append(_Exp(
            full_states, full_actions,
            np.array(rewards, dtype=np.float32),
            full_next_states,
            np.array(dones, dtype=np.float32),
            local_states,         # (2, 24)
            local_next_states     # (2, 24)
        ))

    def sample(self):
        exps = random.sample(self.memory, k=self.batch_size)

        def _t(lst):
            return torch.from_numpy(np.vstack(lst)).float().to(device)

        full_states      = _t([e.full_states      for e in exps])   # (B,48)
        full_actions     = _t([e.full_actions     for e in exps])   # (B,4)
        rewards          = _t([e.rewards          for e in exps])   # (B,2)
        full_next_states = _t([e.full_next_states for e in exps])   # (B,48)
        dones            = _t([e.dones            for e in exps])   # (B,2)

        # local_states: (B, 2, 24)
        local_states = torch.from_numpy(
            np.array([e.local_states for e in exps])
        ).float().to(device)
        local_next_states = torch.from_numpy(
            np.array([e.local_next_states for e in exps])
        ).float().to(device)

        return (full_states, full_actions, rewards,
                full_next_states, dones,
                local_states, local_next_states)

    def __len__(self):
        return len(self.memory)
