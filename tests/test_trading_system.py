"""
Tests for the Step Index AI Trading System

These tests verify the core functionality of the trading system components.
"""

import numpy as np
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_step_index_environment():
    """Test the Step Index trading environment."""
    from step_index_trader.environments.step_index_env import StepIndexEnv
    
    # Create environment
    env = StepIndexEnv(
        initial_balance=10000.0,
        lookback_period=50,
        max_steps=100,
    )
    
    # Test reset
    state, info = env.reset(seed=42)
    
    assert state is not None, "State should not be None"
    assert len(state) == 56, f"State size should be 56, got {len(state)}"
    assert info['balance'] == 10000.0, "Initial balance should be 10000"
    assert info['position'] == 0, "Initial position should be neutral"
    
    # Test step
    next_state, reward, done, truncated, info = env.step(0)  # Hold action
    
    assert next_state is not None, "Next state should not be None"
    assert isinstance(reward, (int, float)), "Reward should be numeric"
    assert isinstance(done, bool), "Done should be boolean"
    assert info['step'] == 1, "Step count should be 1"
    
    # Test buy action
    next_state, reward, done, truncated, info = env.step(1)  # Buy
    assert info['position'] == 1, "Position should be long after buy"
    
    # Test sell to close
    next_state, reward, done, truncated, info = env.step(2)  # Sell
    assert info['position'] == 0, "Position should be neutral after closing"
    
    print("✓ Step Index environment tests passed")


def test_replay_buffer():
    """Test the replay buffer."""
    from step_index_trader.utils.replay_buffer import ReplayBuffer
    
    buffer = ReplayBuffer(capacity=100)
    
    # Test pushing transitions
    for i in range(50):
        state = np.random.randn(10)
        action = np.random.randint(3)
        reward = np.random.randn()
        next_state = np.random.randn(10)
        done = False
        buffer.push(state, action, reward, next_state, done)
    
    assert len(buffer) == 50, f"Buffer should have 50 items, got {len(buffer)}"
    assert buffer.is_ready(32), "Buffer should be ready for batch size 32"
    assert not buffer.is_ready(100), "Buffer should not be ready for batch size 100"
    
    # Test sampling
    states, actions, rewards, next_states, dones = buffer.sample(16)
    
    assert states.shape == (16, 10), "States batch shape incorrect"
    assert actions.shape == (16,), "Actions batch shape incorrect"
    assert rewards.shape == (16,), "Rewards batch shape incorrect"
    
    print("✓ Replay buffer tests passed")


def test_technical_indicators():
    """Test technical indicator calculations."""
    from step_index_trader.utils.indicators import (
        calculate_sma,
        calculate_ema,
        calculate_rsi,
        calculate_momentum,
    )
    
    # Generate test prices
    prices = np.array([100, 101, 102, 101, 103, 104, 103, 105, 106, 107,
                       108, 107, 109, 110, 111, 112, 111, 113, 114, 115])
    
    # Test SMA
    sma = calculate_sma(prices, period=5)
    assert len(sma) == len(prices), "SMA should have same length as prices"
    assert not np.isnan(sma[-1]), "Final SMA value should not be NaN"
    
    # Test EMA
    ema = calculate_ema(prices, period=5)
    assert len(ema) == len(prices), "EMA should have same length as prices"
    
    # Test RSI
    rsi = calculate_rsi(prices, period=14)
    assert len(rsi) == len(prices), "RSI should have same length as prices"
    assert 0 <= rsi[-1] <= 100, "RSI should be between 0 and 100"
    
    # Test momentum
    momentum = calculate_momentum(prices, period=5)
    assert len(momentum) == len(prices), "Momentum should have same length"
    
    print("✓ Technical indicators tests passed")


def test_dqn_agent():
    """Test the DQN agent."""
    from step_index_trader.agents.dqn_agent import DQNAgent
    
    # Create agent
    agent = DQNAgent(
        state_size=56,
        action_size=3,
        hidden_sizes=[64, 64],
        buffer_size=1000,
        batch_size=32,
    )
    
    # Test action selection
    state = np.random.randn(56).astype(np.float32)
    action = agent.select_action(state, training=True)
    
    assert action in [0, 1, 2], f"Action should be 0, 1, or 2, got {action}"
    
    # Test storing transitions
    for _ in range(100):
        next_state = np.random.randn(56).astype(np.float32)
        agent.store_transition(state, action, 0.1, next_state, False)
        state = next_state
    
    # Test learning (should work after enough samples)
    loss = agent.learn()
    # Loss might be None if not enough steps have passed
    
    # Test Q-value retrieval
    q_values = agent.get_q_values(state)
    assert q_values.shape == (3,), "Q-values should have shape (3,)"
    
    print("✓ DQN agent tests passed")


def test_trading_agent():
    """Test the trading agent wrapper."""
    from step_index_trader.agents.trading_agent import TradingAgent, Position
    
    agent = TradingAgent(
        state_size=56,
        initial_balance=10000.0,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
    )
    
    # Test initial state
    assert agent.balance == 10000.0, "Initial balance incorrect"
    assert agent.current_position == Position.NEUTRAL, "Initial position should be neutral"
    
    # Test action execution
    state = np.random.randn(56).astype(np.float32)
    action = agent.get_action(state, current_price=100.0, training=True)
    
    assert action in [0, 1, 2], "Action should be valid"
    
    # Test reset
    agent.reset()
    assert agent.balance == 10000.0, "Balance should reset"
    assert len(agent.equity_curve) == 1, "Equity curve should reset"
    
    print("✓ Trading agent tests passed")


def run_all_tests():
    """Run all tests."""
    print("=" * 50)
    print("Running Step Index AI Trading System Tests")
    print("=" * 50)
    
    test_replay_buffer()
    test_technical_indicators()
    test_step_index_environment()
    test_dqn_agent()
    test_trading_agent()
    
    print("\n" + "=" * 50)
    print("All tests passed! ✓")
    print("=" * 50)


if __name__ == "__main__":
    run_all_tests()
