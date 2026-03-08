"""
Training Pipeline for Step Index AI Trader

This module provides functionality to train the AI agent on the Step Index
environment using reinforcement learning.
"""

import os
import json
import logging
import numpy as np
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple
from tqdm import tqdm

from .environments.step_index_env import StepIndexEnv
from .agents.dqn_agent import DQNAgent
from .agents.trading_agent import TradingAgent

# Configure module logger
logger = logging.getLogger(__name__)


class TrainingConfig:
    """Configuration for training the AI agent."""
    
    def __init__(
        self,
        # Environment settings
        initial_balance: float = 10000.0,
        lookback_period: int = 50,
        max_steps_per_episode: int = 1000,
        
        # Training settings
        num_episodes: int = 1000,
        eval_every: int = 50,
        eval_episodes: int = 10,
        save_every: int = 100,
        
        # Agent settings
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_size: int = 100000,
        batch_size: int = 64,
        hidden_sizes: List[int] = None,
        
        # Paths
        save_dir: str = "models",
        log_dir: str = "logs",
        
        # Other
        seed: Optional[int] = None,
        verbose: bool = True
    ):
        self.initial_balance = initial_balance
        self.lookback_period = lookback_period
        self.max_steps_per_episode = max_steps_per_episode
        
        self.num_episodes = num_episodes
        self.eval_every = eval_every
        self.eval_episodes = eval_episodes
        self.save_every = save_every
        
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.hidden_sizes = hidden_sizes or [256, 256, 128]
        
        self.save_dir = save_dir
        self.log_dir = log_dir
        
        self.seed = seed
        self.verbose = verbose
    
    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TrainingConfig':
        return cls(**config_dict)
    
    def save(self, filepath: str):
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'TrainingConfig':
        with open(filepath, 'r') as f:
            return cls.from_dict(json.load(f))


class Trainer:
    """
    Training pipeline for the Step Index AI Trader.
    
    Handles:
    - Environment setup
    - Agent initialization
    - Training loop
    - Evaluation
    - Logging and checkpointing
    """
    
    def __init__(self, config: Optional[TrainingConfig] = None):
        """
        Initialize the trainer.
        
        Args:
            config: Training configuration
        """
        self.config = config or TrainingConfig()
        
        # Create directories
        os.makedirs(self.config.save_dir, exist_ok=True)
        os.makedirs(self.config.log_dir, exist_ok=True)
        
        # Setup logging
        self._setup_logging()
        
        # Set random seed
        if self.config.seed is not None:
            np.random.seed(self.config.seed)
        
        # Initialize environment
        self.env = StepIndexEnv(
            initial_balance=self.config.initial_balance,
            lookback_period=self.config.lookback_period,
            max_steps=self.config.max_steps_per_episode,
        )
        
        # Get state size from environment
        state_size = self.env.observation_space.shape[0]
        
        # Initialize agent
        self.agent = DQNAgent(
            state_size=state_size,
            action_size=3,
            hidden_sizes=self.config.hidden_sizes,
            learning_rate=self.config.learning_rate,
            gamma=self.config.gamma,
            epsilon_start=self.config.epsilon_start,
            epsilon_end=self.config.epsilon_end,
            epsilon_decay=self.config.epsilon_decay,
            buffer_size=self.config.buffer_size,
            batch_size=self.config.batch_size,
            seed=self.config.seed,
        )
        
        # Training metrics
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.eval_rewards: List[float] = []
        self.losses: List[float] = []
        
        # Best model tracking
        self.best_eval_reward = float('-inf')
    
    def _setup_logging(self):
        """Setup logging configuration."""
        log_file = os.path.join(self.config.log_dir, "training.log")
        
        # Configure file handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        ))
        
        # Configure console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO if self.config.verbose else logging.WARNING)
        console_handler.setFormatter(logging.Formatter('%(message)s'))
        
        # Add handlers to logger
        logger.handlers.clear()
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        logger.setLevel(logging.DEBUG)
    
    def train(self) -> Dict[str, Any]:
        """
        Run the full training loop.
        
        Returns:
            Dictionary containing training metrics
        """
        logger.info("=" * 60)
        logger.info("Starting Training: Step Index AI Trader")
        logger.info("=" * 60)
        logger.info(f"Episodes: {self.config.num_episodes}")
        logger.info(f"Max steps per episode: {self.config.max_steps_per_episode}")
        logger.info(f"Initial balance: ${self.config.initial_balance:,.2f}")
        logger.info("=" * 60)
        
        # Save config
        config_path = os.path.join(self.config.save_dir, "config.json")
        self.config.save(config_path)
        
        pbar = tqdm(range(self.config.num_episodes), desc="Training")
        
        for episode in pbar:
            # Run one episode
            episode_reward, episode_length, episode_losses = self._run_episode(
                training=True
            )
            
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            self.losses.extend(episode_losses)
            
            # Update progress bar
            avg_reward = np.mean(self.episode_rewards[-100:])
            pbar.set_postfix({
                'avg_reward': f'{avg_reward:.2f}',
                'epsilon': f'{self.agent.epsilon:.3f}',
            })
            
            # Evaluation
            if (episode + 1) % self.config.eval_every == 0:
                eval_reward = self._evaluate()
                self.eval_rewards.append(eval_reward)
                
                logger.info(f"Episode {episode + 1}: "
                            f"Eval Reward = {eval_reward:.2f}, "
                            f"Avg Training Reward = {avg_reward:.2f}")
                
                # Save best model
                if eval_reward > self.best_eval_reward:
                    self.best_eval_reward = eval_reward
                    self._save_checkpoint("best_model.pt")
            
            # Periodic saving
            if (episode + 1) % self.config.save_every == 0:
                self._save_checkpoint(f"checkpoint_{episode + 1}.pt")
        
        # Save final model
        self._save_checkpoint("final_model.pt")
        
        # Save training history
        self._save_training_history()
        
        logger.info("")
        logger.info("=" * 60)
        logger.info("Training Complete!")
        logger.info(f"Best Evaluation Reward: {self.best_eval_reward:.2f}")
        logger.info(f"Models saved to: {self.config.save_dir}")
        logger.info("=" * 60)
        
        return {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'eval_rewards': self.eval_rewards,
            'best_eval_reward': self.best_eval_reward,
        }
    
    def _run_episode(
        self,
        training: bool = True
    ) -> Tuple[float, int, List[float]]:
        """
        Run a single episode.
        
        Args:
            training: Whether in training mode
            
        Returns:
            Tuple of (total_reward, episode_length, losses)
        """
        state, info = self.env.reset()
        total_reward = 0
        episode_losses = []
        
        done = False
        truncated = False
        
        while not (done or truncated):
            # Select action
            action = self.agent.select_action(state, training=training)
            
            # Execute action
            next_state, reward, done, truncated, info = self.env.step(action)
            
            total_reward += reward
            
            if training:
                # Store transition
                self.agent.store_transition(
                    state, action, reward, next_state, done or truncated
                )
                
                # Learn
                loss = self.agent.learn()
                if loss is not None:
                    episode_losses.append(loss)
            
            state = next_state
        
        return total_reward, info['step'], episode_losses
    
    def _evaluate(self) -> float:
        """
        Evaluate the agent over multiple episodes.
        
        Returns:
            Average reward over evaluation episodes
        """
        rewards = []
        
        for _ in range(self.config.eval_episodes):
            reward, _, _ = self._run_episode(training=False)
            rewards.append(reward)
        
        return np.mean(rewards)
    
    def _save_checkpoint(self, filename: str):
        """Save a model checkpoint."""
        filepath = os.path.join(self.config.save_dir, filename)
        self.agent.save(filepath)
    
    def _save_training_history(self):
        """Save training history to JSON."""
        history = {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'eval_rewards': self.eval_rewards,
            'best_eval_reward': self.best_eval_reward,
        }
        
        filepath = os.path.join(self.config.log_dir, "training_history.json")
        with open(filepath, 'w') as f:
            json.dump(history, f, indent=2)
    
    def load_checkpoint(self, filename: str):
        """Load a model checkpoint."""
        filepath = os.path.join(self.config.save_dir, filename)
        self.agent.load(filepath)


def train_agent(
    num_episodes: int = 1000,
    save_dir: str = "models",
    **config_kwargs
) -> Trainer:
    """
    Convenience function to train an agent with default settings.
    
    Args:
        num_episodes: Number of training episodes
        save_dir: Directory to save models
        **config_kwargs: Additional configuration options
        
    Returns:
        The trainer object with trained agent
    """
    config = TrainingConfig(
        num_episodes=num_episodes,
        save_dir=save_dir,
        **config_kwargs
    )
    
    trainer = Trainer(config)
    trainer.train()
    
    return trainer
