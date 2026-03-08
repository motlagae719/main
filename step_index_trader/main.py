#!/usr/bin/env python3
"""
Step Index AI Trading System - Main Entry Point

This script provides the main interface for training, evaluating, and
using the AI trading agent for Step Index.

Usage:
    python -m step_index_trader.main train [--episodes N] [--save-dir DIR]
    python -m step_index_trader.main evaluate [--model PATH] [--episodes N]
    python -m step_index_trader.main demo [--model PATH]
"""

import argparse
import sys
import os

import numpy as np


def train_command(args):
    """Train the AI trading agent."""
    from .trainer import TrainingConfig, Trainer
    
    config = TrainingConfig(
        num_episodes=args.episodes,
        save_dir=args.save_dir,
        log_dir=args.log_dir,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        seed=args.seed,
        verbose=args.verbose,
    )
    
    trainer = Trainer(config)
    results = trainer.train()
    
    print(f"\nTraining completed!")
    print(f"Final average reward: {np.mean(results['episode_rewards'][-100:]):.2f}")
    print(f"Best evaluation reward: {results['best_eval_reward']:.2f}")


def evaluate_command(args):
    """Evaluate a trained agent."""
    from .environments.step_index_env import StepIndexEnv
    from .agents.dqn_agent import DQNAgent
    
    # Create environment
    env = StepIndexEnv(
        initial_balance=10000.0,
        lookback_period=50,
        max_steps=args.steps,
    )
    
    state_size = env.observation_space.shape[0]
    
    # Create and load agent
    agent = DQNAgent(state_size=state_size, action_size=3)
    agent.load(args.model)
    
    # Run evaluation episodes
    rewards = []
    stats_list = []
    
    for episode in range(args.episodes):
        state, info = env.reset()
        total_reward = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            action = agent.select_action(state, training=False)
            state, reward, done, truncated, info = env.step(action)
            total_reward += reward
        
        rewards.append(total_reward)
        stats_list.append(info)
        
        if args.verbose:
            print(f"Episode {episode + 1}: "
                  f"Reward = {total_reward:.2f}, "
                  f"Equity = ${info['equity']:,.2f}, "
                  f"Win Rate = {info['win_rate']:.1%}")
    
    # Print summary
    print("\n" + "=" * 50)
    print("Evaluation Summary")
    print("=" * 50)
    print(f"Episodes: {args.episodes}")
    print(f"Average Reward: {np.mean(rewards):.2f} (+/- {np.std(rewards):.2f})")
    print(f"Average Win Rate: {np.mean([s['win_rate'] for s in stats_list]):.1%}")
    print(f"Average Final Equity: ${np.mean([s['equity'] for s in stats_list]):,.2f}")


def demo_command(args):
    """Run a demo of the trading agent."""
    from .environments.step_index_env import StepIndexEnv
    from .agents.dqn_agent import DQNAgent
    
    print("=" * 60)
    print("Step Index AI Trading Demo")
    print("=" * 60)
    
    # Create environment
    env = StepIndexEnv(
        initial_balance=10000.0,
        lookback_period=50,
        max_steps=args.steps,
        render_mode="human"
    )
    
    state_size = env.observation_space.shape[0]
    
    # Create agent
    agent = DQNAgent(state_size=state_size, action_size=3)
    
    # Load model if provided
    if args.model and os.path.exists(args.model):
        agent.load(args.model)
        print(f"Loaded model from: {args.model}")
    else:
        print("Running with untrained agent (random exploration)")
        agent.epsilon = 1.0  # Full exploration
    
    # Run demo
    state, info = env.reset()
    total_reward = 0
    done = False
    truncated = False
    
    action_names = {0: "HOLD", 1: "BUY", 2: "SELL"}
    
    print("\nStarting trading session...")
    print("-" * 60)
    
    step = 0
    while not (done or truncated):
        # Get action and Q-values
        q_values = agent.get_q_values(state)
        action = agent.select_action(state, training=False)
        
        # Execute action
        state, reward, done, truncated, info = env.step(action)
        total_reward += reward
        step += 1
        
        # Print status every 50 steps
        if step % 50 == 0:
            print(f"Step {step}: Action = {action_names[action]}, "
                  f"Price = {info['current_price']:.2f}, "
                  f"Position = {info['position']}, "
                  f"Equity = ${info['equity']:,.2f}")
    
    # Final summary
    print("\n" + "=" * 60)
    print("Trading Session Complete")
    print("=" * 60)
    print(f"Total Steps: {info['step']}")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"Final Equity: ${info['equity']:,.2f}")
    print(f"Return: {((info['equity'] / 10000) - 1) * 100:.2f}%")
    print(f"Total Trades: {info['total_trades']}")
    print(f"Win Rate: {info['win_rate']:.1%}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Step Index AI Trading System",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train the AI agent")
    train_parser.add_argument(
        "--episodes", type=int, default=1000,
        help="Number of training episodes (default: 1000)"
    )
    train_parser.add_argument(
        "--save-dir", type=str, default="models",
        help="Directory to save models (default: models)"
    )
    train_parser.add_argument(
        "--log-dir", type=str, default="logs",
        help="Directory for logs (default: logs)"
    )
    train_parser.add_argument(
        "--learning-rate", type=float, default=1e-4,
        help="Learning rate (default: 0.0001)"
    )
    train_parser.add_argument(
        "--batch-size", type=int, default=64,
        help="Training batch size (default: 64)"
    )
    train_parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility"
    )
    train_parser.add_argument(
        "--verbose", action="store_true", default=True,
        help="Print detailed progress"
    )
    train_parser.set_defaults(func=train_command)
    
    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a trained agent")
    eval_parser.add_argument(
        "--model", type=str, required=True,
        help="Path to trained model"
    )
    eval_parser.add_argument(
        "--episodes", type=int, default=100,
        help="Number of evaluation episodes (default: 100)"
    )
    eval_parser.add_argument(
        "--steps", type=int, default=1000,
        help="Max steps per episode (default: 1000)"
    )
    eval_parser.add_argument(
        "--verbose", action="store_true", default=False,
        help="Print per-episode results"
    )
    eval_parser.set_defaults(func=evaluate_command)
    
    # Demo command
    demo_parser = subparsers.add_parser("demo", help="Run interactive demo")
    demo_parser.add_argument(
        "--model", type=str, default=None,
        help="Path to trained model (optional)"
    )
    demo_parser.add_argument(
        "--steps", type=int, default=500,
        help="Max steps for demo (default: 500)"
    )
    demo_parser.set_defaults(func=demo_command)
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    
    args.func(args)


if __name__ == "__main__":
    main()
