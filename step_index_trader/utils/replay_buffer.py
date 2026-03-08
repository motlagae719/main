"""
Replay Buffer for Experience Replay in Reinforcement Learning

This module implements a replay buffer for storing and sampling transitions
during the training of DQN and similar RL algorithms.
"""

import numpy as np
from collections import deque
import random
from typing import Tuple, List, Optional


class ReplayBuffer:
    """
    Experience replay buffer for DQN training.
    
    Stores transitions (state, action, reward, next_state, done) and provides
    methods for adding new experiences and sampling batches for training.
    """
    
    def __init__(self, capacity: int = 100000, seed: Optional[int] = None):
        """
        Initialize the replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
            seed: Random seed for reproducible sampling
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
        if seed is not None:
            random.seed(seed)
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """
        Add a transition to the buffer.
        
        Args:
            state: Current state observation
            action: Action taken
            reward: Reward received
            next_state: Next state observation
            done: Whether episode ended
        """
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        Sample a batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
        """
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        
        states = np.array([t[0] for t in batch])
        actions = np.array([t[1] for t in batch])
        rewards = np.array([t[2] for t in batch])
        next_states = np.array([t[3] for t in batch])
        dones = np.array([t[4] for t in batch])
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        """Return the current size of the buffer."""
        return len(self.buffer)
    
    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough samples for training."""
        return len(self.buffer) >= batch_size


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized Experience Replay buffer.
    
    Samples transitions based on their TD-error priority, giving more
    weight to transitions that the agent can learn more from.
    """
    
    def __init__(
        self,
        capacity: int = 100000,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001,
        seed: Optional[int] = None
    ):
        """
        Initialize the prioritized replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
            alpha: Priority exponent (0 = uniform, 1 = full prioritization)
            beta: Importance sampling exponent
            beta_increment: How much to increase beta each sampling
            seed: Random seed
        """
        super().__init__(capacity, seed)
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.priorities = deque(maxlen=capacity)
        self.max_priority = 1.0
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Add transition with maximum priority."""
        super().push(state, action, reward, next_state, done)
        self.priorities.append(self.max_priority)
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        Sample batch with prioritized probabilities.
        
        Returns:
            Tuple of (states, actions, rewards, next_states, dones, indices, weights)
        """
        n = len(self.buffer)
        batch_size = min(batch_size, n)
        
        # Calculate sampling probabilities
        priorities = np.array(self.priorities)
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices based on priorities
        indices = np.random.choice(n, batch_size, p=probabilities, replace=False)
        
        # Calculate importance sampling weights
        self.beta = min(1.0, self.beta + self.beta_increment)
        weights = (n * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()
        
        # Get batch data
        batch = [self.buffer[idx] for idx in indices]
        
        states = np.array([t[0] for t in batch])
        actions = np.array([t[1] for t in batch])
        rewards = np.array([t[2] for t in batch])
        next_states = np.array([t[3] for t in batch])
        dones = np.array([t[4] for t in batch])
        
        return states, actions, rewards, next_states, dones, indices, weights
    
    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """
        Update priorities based on TD-errors.
        
        Args:
            indices: Indices of transitions to update
            td_errors: New TD-errors for those transitions
        """
        for idx, td_error in zip(indices, td_errors):
            priority = abs(td_error) + 1e-6  # Small constant to prevent zero priority
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)
