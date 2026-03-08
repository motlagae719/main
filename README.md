# Step Index AI Trading System

A reinforcement learning-based AI system designed to learn and trade Step Index, a synthetic index that moves in fixed steps with equal probability of going up or down.

## Overview

This project implements a Deep Q-Network (DQN) agent that learns to trade Step Index through reinforcement learning. The AI learns optimal trading strategies by interacting with a simulated Step Index environment.

### What is Step Index?

Step Index is a synthetic index offered by brokers like Deriv. It has unique characteristics:
- **Fixed step movements**: Prices move in fixed increments (typically 0.1)
- **Equal probability**: 50/50 chance of going up or down at each tick
- **Continuous trading**: Available 24/7
- **No external factors**: Price movements are purely random, not influenced by market news

## Features

- **Deep Q-Network (DQN)** with modern improvements:
  - Double DQN for reduced overestimation
  - Dueling architecture for better value estimation
  - Prioritized experience replay
  - Soft target network updates
  
- **Realistic trading environment**:
  - Step Index price simulation
  - Position management (Long, Short, Neutral)
  - Trading costs (spread simulation)
  - Technical indicators
  
- **Risk management**:
  - Stop loss
  - Take profit
  - Position sizing
  - Drawdown tracking

## Installation

```bash
# Clone the repository
git clone https://github.com/motlagae719/main.git
cd main

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Training the AI

Train the AI agent to learn trading strategies:

```bash
# Basic training (1000 episodes)
python -m step_index_trader.main train

# Custom training
python -m step_index_trader.main train --episodes 5000 --save-dir my_models
```

### Evaluating the Agent

Evaluate a trained model:

```bash
python -m step_index_trader.main evaluate --model models/best_model.pt --episodes 100
```

### Running a Demo

See the AI in action:

```bash
# With trained model
python -m step_index_trader.main demo --model models/best_model.pt

# Without model (random actions)
python -m step_index_trader.main demo
```

## Project Structure

```
step_index_trader/
├── __init__.py              # Package initialization
├── main.py                  # CLI entry point
├── trainer.py               # Training pipeline
├── environments/
│   ├── __init__.py
│   └── step_index_env.py    # Step Index trading environment
├── agents/
│   ├── __init__.py
│   ├── dqn_agent.py         # DQN implementation
│   └── trading_agent.py     # High-level trading agent
└── utils/
    ├── __init__.py
    ├── replay_buffer.py     # Experience replay
    └── indicators.py        # Technical indicators
```

## Configuration

Training can be configured through command line arguments or by modifying `TrainingConfig`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_episodes` | 1000 | Number of training episodes |
| `learning_rate` | 0.0001 | Neural network learning rate |
| `gamma` | 0.99 | Discount factor |
| `epsilon_start` | 1.0 | Initial exploration rate |
| `epsilon_end` | 0.01 | Final exploration rate |
| `batch_size` | 64 | Training batch size |
| `buffer_size` | 100000 | Replay buffer capacity |

## How It Works

### The Environment

The `StepIndexEnv` simulates Step Index trading:
- **State**: Price history (normalized), current position, unrealized P&L, technical indicators
- **Actions**: Hold (0), Buy (1), Sell (2)
- **Rewards**: Based on equity changes, with small penalties/bonuses for trading behavior

### The Agent

The DQN agent learns to maximize cumulative rewards:
1. Observes the current market state
2. Selects an action (explore vs exploit)
3. Receives reward based on outcome
4. Stores experience in replay buffer
5. Learns from batches of past experiences

### Training Process

1. Agent interacts with the environment
2. Experiences are stored in replay buffer
3. Agent samples batches and updates neural network
4. Target network is soft-updated
5. Exploration rate gradually decreases

## Usage Examples

### Programmatic Usage

```python
from step_index_trader import StepIndexEnv, DQNAgent

# Create environment
env = StepIndexEnv(
    initial_balance=10000,
    lookback_period=50,
    max_steps=1000
)

# Create agent
agent = DQNAgent(
    state_size=env.observation_space.shape[0],
    action_size=3,
    learning_rate=1e-4
)

# Training loop
for episode in range(100):
    state, info = env.reset()
    done = False
    
    while not done:
        action = agent.select_action(state, training=True)
        next_state, reward, done, truncated, info = env.step(action)
        agent.store_transition(state, action, reward, next_state, done)
        agent.learn()
        state = next_state
```

### Using the TradingAgent Wrapper

```python
from step_index_trader import TradingAgent

# Create agent with risk management
agent = TradingAgent(
    state_size=56,
    initial_balance=10000,
    stop_loss_pct=0.02,
    take_profit_pct=0.04
)

# Get action with risk management
action = agent.get_action(state, current_price, training=False)
```

## Performance Considerations

- **Training time**: ~30-60 minutes for 1000 episodes on CPU
- **GPU acceleration**: Automatically uses CUDA if available
- **Memory**: ~500MB for default buffer size

## Important Disclaimer

⚠️ **This is an educational project for learning purposes only.**

- This AI is trained on simulated data, not real market data
- Past performance does not guarantee future results
- Step Index is a synthetic instrument with random price movements
- Do not use this system for real trading without extensive testing and risk assessment
- Always practice responsible trading and risk management

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

MIT License - See LICENSE file for details