# Project Report — Collaboration and Competition with MADDPG

## 1. Learning Algorithm

### Multi-Agent Deep Deterministic Policy Gradient (MADDPG)

This project uses **MADDPG**:

> Lowe et al., *"Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments"*, NeurIPS 2017

MADDPG extends DDPG to multi-agent settings using a **centralised training / decentralised execution** paradigm:

- During **training**: each agent's Critic has access to ALL agents' observations and actions — providing a stable, non-stationary-free Q-function estimate
- During **execution**: each agent's Actor uses only its own local observation — fully decentralised

---

### Why Standard DDPG Fails for Multi-Agent

In a multi-agent environment, from any single agent's perspective, the environment is **non-stationary**: the other agent's policy is also changing. Standard single-agent RL algorithms fail because they assume a stationary environment (their own actions fully determine transitions).

MADDPG resolves this by giving each critic the ability to condition on all agents' information during training — making the perceived environment stationary from any single critic's view.

---

### Algorithm Step-by-Step

1. Initialise 2 agents, each with:
   - Local Actor μᵢ(sᵢ;θ_μᵢ) + target copy
   - Centralised Critic Qᵢ(s₁,s₂,a₁,a₂;θ_Qᵢ) + target copy
2. Single shared replay buffer **D** (capacity 1M)
3. For each episode, reset OUNoise; observe states **s = [s₁, s₂]**
4. For each timestep:
   - Each agent selects: **aᵢ = clip(μᵢ(sᵢ) + noise, −1, 1)**
   - Execute both actions, observe **r = [r₁, r₂]**, **s' = [s₁', s₂']**
   - Store **(s₁‖s₂, a₁‖a₂, r, s₁'‖s₂', done)** in **D**
   - Every 2 steps, for each agent i:
     - Sample mini-batch from **D**
     - **Critic update:** minimise TD error with targets from centralised Q-targets
     - **Actor update:** maximise expected Q via policy gradient
     - **Soft-update:** both target networks (τ = 0.06)
5. Episode score = max(cumulative_r₁, cumulative_r₂)

---

### Hyperparameter Table

| Hyperparameter | Value | Rationale |
|----------------|-------|-----------|
| `BUFFER_SIZE` | 1,000,000 | Large buffer for slow-starting Tennis rally data |
| `BATCH_SIZE` | 256 | Larger batch for stable Q-estimates |
| `GAMMA` | 0.99 | Long-horizon task (keep ball in play) |
| `TAU` | 0.06 | Higher than single-agent (faster target tracking in multi-agent) |
| `LR_ACTOR` | 1e-3 | Standard Adam rate |
| `LR_CRITIC` | 1e-3 | Same rate (centralised critic needs adequate learning speed) |
| `UPDATE_EVERY` | 2 | Update every 2 env steps |
| `UPDATE_TIMES` | 1 | 1 pass per trigger (more passes increased instability) |
| OU `theta` | 0.15 | Standard mean-reversion |
| OU `sigma` | 0.10 | Lower than default for stability |

---

## 2. Neural Network Architecture

### Actor Network (per agent — 2 identical instances)

Maps **local observation → 2 actions ∈ [−1, 1]**.

```
Input:           24 units  (local state per agent)
BatchNorm1d      (24)
FC Layer 1:      24 → 256, BatchNorm, ReLU
FC Layer 2:      256 → 128, ReLU
Output:          128 → 2, Tanh
```

**Parameters:** ~42,500 per actor (×2 instances = ~85,000 total for actors)

### Critic Network (per agent — 2 instances with different weights)

Centralised: maps **(joint obs, all actions) → scalar Q-value**.

```
Input:           48 units  (24 × 2 agents, concatenated)
BatchNorm1d      (48)
FC Layer 1:      48 → 256, ReLU
[Concatenate all actions: 256 + 4 = 260]
FC Layer 2:      260 → 256, ReLU
Output:          256 → 1   (linear — unbounded Q-value)
```

**Parameters:** ~79,500 per critic (×2 instances = ~159,000 total for critics)

**Key design choices:**
- **BatchNorm on input** stabilises training across diverse joint observation scales
- **Actions injected after first layer** (not at input) — allows state representation to develop before action influence, following MADDPG paper
- **Linear output** — Q-values are unbounded
- **Fan-in initialisation** for hidden layers; uniform(±3e-3) for output

---

## 3. Training Results

### Reward Curve

![Reward Curve](training_plot.png)

MADDPG for Tennis shows a characteristic slow ramp followed by rapid improvement once agents discover how to rally:

| Episode Range | Max Score | Phase |
|---------------|-----------|-------|
| 1–600 | ~0 | Agents rarely touch ball; sparse reward |
| 600–900 | 0–0.1 | Occasional hits; Q-values starting to learn |
| 900–1100 | 0.1–0.4 | Agents developing rally strategy |
| 1100–1299 | 0.4–0.8 | Consistent rallies; rapid score improvement |
| 1299+ | ≥0.5 avg | **Solved** |

### Key Metrics

| Metric | Value |
|--------|-------|
| **Episodes to solve** | **1,299** |
| 100-episode avg at solve | 0.512 |
| Final 100-episode avg | 0.787 |
| Peak episode score | 0.923 |
| Evaluation score (greedy, no noise) | 0.700 |

**Note on instability:** Multi-agent RL commonly exhibits training instability (sudden performance collapse after solving). The Udacity benchmark plot shows scores collapsing around episode 2500. Using a higher τ (0.06) and lower σ (0.10) helped maintain stability in this implementation.

---

## 4. Ideas for Future Work

### 1. Prioritised Experience Replay (PER)
Early Tennis training produces nearly all zero-reward experiences (ball rarely in play). PER would up-sample the rare positive-reward experiences, dramatically accelerating early learning in this sparse-reward setting.

### 2. Self-Play Curriculum
Start agents playing against a frozen copy of themselves from earlier training. As the policy improves, update the opponent. This structured curriculum reduces the instability common in cooperative MADDPG and can achieve much higher peak performance.

### 3. MAPPO (Multi-Agent PPO)
PPO with centralised value function. More stable than MADDPG due to the clipped surrogate objective preventing large policy updates. Recent work shows MAPPO often matches or exceeds MADDPG on cooperative tasks.

### 4. Shared Actor Network
Following the Udacity benchmark approach: both agents use a single shared Actor network. With symmetric roles in Tennis, weight sharing acts as a strong regulariser and can halve training time while maintaining cooperative behaviour.

### 5. Recurrent Policies (R-MADDPG)
Replace the feedforward Actor with an LSTM to handle partial observability. The 3-frame stacking in Tennis is a heuristic; a recurrent policy would learn to use history more efficiently.

### 6. Reward Shaping
Add auxiliary rewards (e.g., small reward for keeping the ball close to the net) to guide exploration during the sparse early phase. Potential-based reward shaping preserves the optimal policy of the original problem.

---

## 5. References

1. Lowe, R. et al. (2017). [Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments](https://arxiv.org/abs/1706.02275). *NeurIPS*.
2. Lillicrap, T.P. et al. (2016). [Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971). *ICLR*.
3. Schaul, T. et al. (2016). [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952). *ICLR*.
4. Yu, C. et al. (2022). [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955). *NeurIPS*.
5. Peng, X.B. et al. (2018). [DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills](https://arxiv.org/abs/1804.02717). *SIGGRAPH*.
