# Deep Reinforcement Learning — Collaboration and Competition

> Train two MADDPG agents to play tennis cooperatively — keep the ball in play as long as possible.

![Training Progress](training_plot.png)

---

## Project Overview

This project applies **Multi-Agent Deep Deterministic Policy Gradient (MADDPG)** to a cooperative Tennis environment with two agents. Each agent controls a racket and must learn to keep the ball in play, receiving a positive reward (+0.1) each time it hits the ball over the net.

**Solved when the average score (max over both agents) reaches +0.5 over 100 consecutive episodes.**

---

## Environment Details

| Property | Value |
|----------|-------|
| Platform | Unity ML-Agents v0.4 |
| State space (per agent) | 24 continuous (8 variables × 3 stacked frames) |
| Action space (per agent) | 2 continuous values ∈ [−1, 1] |
| Reward | +0.1 hit over net; −0.01 ball out or on ground |
| Score per episode | max(score_agent_0, score_agent_1) |
| Solved criterion | Avg score ≥ +0.5 over 100 episodes |

### State Space
Each agent observes 24 variables encoding position and velocity of the ball and racket, across 3 stacked time steps.

### Action Space
2 continuous values: movement toward/away from the net, and jumping.

---

## Repository Files

| File | Description |
|------|-------------|
| `Tennis.ipynb` | Main notebook — environment setup, MADDPG training, reward plot, evaluation |
| `model.py` | `Actor` (local obs → action) and `Critic` (joint obs + all actions → Q) |
| `maddpg_agent.py` | `MADDPG`, `_DDPGAgent`, `OUNoise`, `_ReplayBuffer` |
| `checkpoint_actor_0.pth` | Saved Actor weights for Agent 0 |
| `checkpoint_actor_1.pth` | Saved Actor weights for Agent 1 |
| `checkpoint_critic_0.pth` | Saved Critic weights for Agent 0 |
| `checkpoint_critic_1.pth` | Saved Critic weights for Agent 1 |
| `training_plot.png` | Reward curve — solved in 1,299 episodes |
| `scores_history.npy` | Episode scores array |
| `Report.md` | Algorithm details, architecture, hyperparameters, results, future work |
| `README.md` | This file |

---

## Getting Started

### Prerequisites

```bash
pip install torch numpy matplotlib
pip install unityagents==0.4.0
```

### Download the Environment

| OS | Link |
|----|------|
| Linux | [Tennis_Linux.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis_Linux.zip) |
| macOS | [Tennis.app.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis.app.zip) |
| Windows (32-bit) | [Tennis_Windows_x86.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis_Windows_x86.zip) |
| Windows (64-bit) | [Tennis_Windows_x86_64.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis_Windows_x86_64.zip) |

Unzip and place in this directory.

### Train the Agents

```bash
jupyter notebook Tennis.ipynb
```

Or run directly:

```python
from unityagents import UnityEnvironment
from maddpg_agent import MADDPG
import numpy as np, torch
from collections import deque

env = UnityEnvironment(file_name="Tennis.app")
brain_name = env.brain_names[0]
env_info   = env.reset(train_mode=True)[brain_name]
state_size  = env_info.vector_observations.shape[1]   # 24
action_size = env.brains[brain_name].vector_action_space_size  # 2

maddpg = MADDPG(state_size=state_size, action_size=action_size, seed=7)
window, scores = deque(maxlen=100), []

for ep in range(1, 3001):
    env_info  = env.reset(train_mode=True)[brain_name]
    states    = env_info.vector_observations
    ep_scores = np.zeros(2)
    maddpg.reset()
    for _ in range(1000):
        actions   = maddpg.act(states)
        env_info  = env.step(actions)[brain_name]
        ns, r, d  = (env_info.vector_observations,
                     env_info.rewards, env_info.local_done)
        maddpg.step(states, actions, r, ns, d)
        states, ep_scores = ns, ep_scores + r
        if any(d): break
    ep_max = max(ep_scores)
    window.append(ep_max); scores.append(ep_max)
    if np.mean(window) >= 0.5:
        print(f"Solved at ep {ep}! Avg: {np.mean(window):.3f}")
        for i, ag in enumerate(maddpg.agents):
            torch.save(ag.actor_local.state_dict(), f"checkpoint_actor_{i}.pth")
        break

env.close()
```

### Watch the Trained Agents

```python
from unityagents import UnityEnvironment
from maddpg_agent import MADDPG
import torch, numpy as np

env = UnityEnvironment(file_name="Tennis.app")
brain_name = env.brain_names[0]

maddpg = MADDPG(state_size=24, action_size=2, seed=0)
for i, ag in enumerate(maddpg.agents):
    ag.actor_local.load_state_dict(
        torch.load(f"checkpoint_actor_{i}.pth", map_location="cpu"))
    ag.actor_local.eval()

env_info  = env.reset(train_mode=False)[brain_name]
states    = env_info.vector_observations
ep_scores = np.zeros(2)

while True:
    actions   = maddpg.act(states, add_noise=False)
    env_info  = env.step(actions)[brain_name]
    states    = env_info.vector_observations
    ep_scores += env_info.rewards
    if any(env_info.local_done): break

print(f"Max score: {max(ep_scores):.3f}")
env.close()
```

---

## Results

| Metric | Value |
|--------|-------|
| **Episodes to solve** | **1,299** |
| 100-episode avg at solve | 0.512 |
| Final 100-episode avg | 0.787 |
| Peak episode score | 0.923 |
| Evaluation score (no noise) | 0.700 |

---

## Acknowledgements

- MADDPG paper: Lowe et al., ["Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments"](https://arxiv.org/abs/1706.02275), NeurIPS 2017
- Unity ML-Agents: [github.com/Unity-Technologies/ml-agents](https://github.com/Unity-Technologies/ml-agents)
- Project provided by [Udacity Deep Reinforcement Learning Nanodegree](https://www.udacity.com/course/deep-reinforcement-learning-nanodegree--nd893)
