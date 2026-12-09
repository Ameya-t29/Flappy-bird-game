# 🐦 Flappy Bird DQN Agent

A Deep Q-Network (DQN) agent that learns to play Flappy Bird **from scratch**, with no hardcoded rules, using Reinforcement Learning. Built with PyTorch and Gymnasium.

**Best high score achieved: 98** 🎯

---

## 📖 Overview

The agent starts with zero knowledge of the game. It observes the environment state, picks actions (flap or do nothing), and receives rewards or penalties. Over thousands of episodes it learns an optimal policy by maximizing cumulative reward.

## 🧠 How It Works

| Component | Purpose |
|---|---|
| **Policy Network** | Estimates Q-values and selects actions |
| **Target Network** | Provides stable Q-value targets, periodically synced with the policy network |
| **Experience Replay** | Stores past transitions and samples random mini-batches to break correlation |
| **Epsilon-Greedy Exploration** | Balances exploration and exploitation, with epsilon decaying over time |
| **Bellman Equation** | Computes target Q-values: `y = r + γ · max Q_target(s', a')` |

**Loss function:** Mean Squared Error between predicted and target Q-values
**Optimizer:** Adam

## 🛠️ Tech Stack

- Python 3
- PyTorch
- Gymnasium
- flappy-bird-gymnasium
- PyYAML

## 📂 Project Structure

```
├── agent.py               # Training and testing logic
├── dqn.py                 # Neural network architecture
├── experience_replay.py   # Replay memory implementation
├── parameters.yaml        # Hyperparameter sets
└── runs/                  # Saved models (.pt) and training logs
```

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

### 2. Install dependencies
```bash
pip install torch gymnasium flappy-bird-gymnasium pyyaml
```

### 3. Train the agent
```bash
python agent.py flappybird1 --train
```

### 4. Watch the trained agent play
```bash
python agent.py flappybird1
```

## ⚙️ Hyperparameters

Configured in `parameters.yaml`:

| Parameter | Description |
|---|---|
| `alpha` | Learning rate |
| `gamma` | Discount factor |
| `epsilon_init` / `epsilon_min` / `epsilon_decay` | Exploration schedule |
| `replay_memory_size` | Replay buffer capacity |
| `minibatch_size` | Samples per training step |
| `network_sync_rate` | Steps between target network updates |
| `reward_thereshold` | Episode reward cap |

## 📊 Results

- **Best score:** 98
- The best-performing model is saved automatically to `runs/` during training, and best-reward events are logged.

## 🔮 Future Improvements

- Double DQN to reduce Q-value overestimation
- Dueling network architecture
- Prioritized Experience Replay
- Training reward curve visualization

## 🤝 Contributing

Suggestions and pull requests are welcome. Feel free to open an issue.

## 📜 License

This project is licensed under the MIT License.

---

⭐ If you found this project interesting, consider giving it a star!
