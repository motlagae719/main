"""
Step Index AI Trading System

A reinforcement learning-based AI system designed to learn and trade Step Index,
a synthetic index that moves in fixed steps with equal probability of going up or down.
"""

__version__ = "1.0.0"
__author__ = "AI Trading Team"

from .environments.step_index_env import StepIndexEnv
from .agents.dqn_agent import DQNAgent
from .agents.trading_agent import TradingAgent

__all__ = ["StepIndexEnv", "DQNAgent", "TradingAgent"]
