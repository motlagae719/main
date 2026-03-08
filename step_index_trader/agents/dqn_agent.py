"""
Deep Q-Network (DQN) Agent for Step Index Trading

This module implements a DQN agent with various improvements including:
- Double DQN for reduced overestimation
- Dueling architecture for better value estimation
- Prioritized experience replay
- Target network with soft updates
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List
import os

from ..utils.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer


class DQNNetwork(nn.Module):
    """
    Neural network for Q-value estimation.
    
    Uses a dueling architecture that separately estimates:
    - State value V(s)
    - Action advantages A(s, a)
    
    Q(s, a) = V(s) + A(s, a) - mean(A(s, .))
    """
    
    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden_sizes: List[int] = [256, 256, 128],
        dueling: bool = True
    ):
        """
        Initialize the DQN network.
        
        Args:
            state_size: Size of the state observation
            action_size: Number of possible actions
            hidden_sizes: List of hidden layer sizes
            dueling: Whether to use dueling architecture
        """
        super().__init__()
        
        self.dueling = dueling
        
        # Shared feature extraction layers
        layers = []
        prev_size = state_size
        for hidden_size in hidden_sizes[:-1]:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_size = hidden_size
        
        self.feature_layer = nn.Sequential(*layers)
        
        if dueling:
            # Value stream
            self.value_stream = nn.Sequential(
                nn.Linear(prev_size, hidden_sizes[-1]),
                nn.ReLU(),
                nn.Linear(hidden_sizes[-1], 1)
            )
            
            # Advantage stream
            self.advantage_stream = nn.Sequential(
                nn.Linear(prev_size, hidden_sizes[-1]),
                nn.ReLU(),
                nn.Linear(hidden_sizes[-1], action_size)
            )
        else:
            # Standard Q-value output
            self.q_layer = nn.Sequential(
                nn.Linear(prev_size, hidden_sizes[-1]),
                nn.ReLU(),
                nn.Linear(hidden_sizes[-1], action_size)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: State tensor
            
        Returns:
            Q-values for each action
        """
        features = self.feature_layer(x)
        
        if self.dueling:
            value = self.value_stream(features)
            advantages = self.advantage_stream(features)
            # Combine using dueling formula
            q_values = value + advantages - advantages.mean(dim=1, keepdim=True)
        else:
            q_values = self.q_layer(features)
        
        return q_values


class DQNAgent:
    """
    Deep Q-Network agent for trading Step Index.
    
    Features:
    - Double DQN to reduce overestimation
    - Dueling architecture
    - Prioritized experience replay
    - Epsilon-greedy exploration with decay
    - Soft target network updates
    """
    
    def __init__(
        self,
        state_size: int,
        action_size: int = 3,
        hidden_sizes: List[int] = [256, 256, 128],
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_size: int = 100000,
        batch_size: int = 64,
        tau: float = 0.005,
        update_every: int = 4,
        double_dqn: bool = True,
        dueling: bool = True,
        prioritized_replay: bool = True,
        grad_clip_norm: float = 1.0,
        device: Optional[str] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize the DQN agent.
        
        Args:
            state_size: Size of state observation
            action_size: Number of actions (Hold, Buy, Sell)
            hidden_sizes: Network hidden layer sizes
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Minimum exploration rate
            epsilon_decay: Epsilon decay rate
            buffer_size: Replay buffer capacity
            batch_size: Training batch size
            tau: Soft update interpolation parameter
            update_every: Steps between network updates
            double_dqn: Use Double DQN
            dueling: Use Dueling architecture
            prioritized_replay: Use Prioritized Experience Replay
            grad_clip_norm: Maximum norm for gradient clipping
            device: Torch device ('cuda' or 'cpu')
            seed: Random seed
        """
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.grad_clip_norm = grad_clip_norm
        self.batch_size = batch_size
        self.tau = tau
        self.update_every = update_every
        self.double_dqn = double_dqn
        self.prioritized_replay = prioritized_replay
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Initialize networks
        self.policy_net = DQNNetwork(
            state_size, action_size, hidden_sizes, dueling
        ).to(self.device)
        
        self.target_net = DQNNetwork(
            state_size, action_size, hidden_sizes, dueling
        ).to(self.device)
        
        # Copy weights to target network
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        
        # Replay buffer
        if prioritized_replay:
            self.memory = PrioritizedReplayBuffer(buffer_size, seed=seed)
        else:
            self.memory = ReplayBuffer(buffer_size, seed=seed)
        
        # Step counter
        self.step_count = 0
        
        # Training metrics
        self.losses = []
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select an action using epsilon-greedy policy.
        
        Args:
            state: Current state observation
            training: Whether in training mode (enables exploration)
            
        Returns:
            Selected action (0=Hold, 1=Buy, 2=Sell)
        """
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_size)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        
        return q_values.argmax(dim=1).item()
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Store a transition in the replay buffer."""
        self.memory.push(state, action, reward, next_state, done)
    
    def learn(self) -> Optional[float]:
        """
        Perform one learning step.
        
        Returns:
            Loss value if learning occurred, None otherwise
        """
        self.step_count += 1
        
        # Only learn every update_every steps
        if self.step_count % self.update_every != 0:
            return None
        
        # Check if enough samples
        if not self.memory.is_ready(self.batch_size):
            return None
        
        # Sample batch
        if self.prioritized_replay:
            states, actions, rewards, next_states, dones, indices, weights = \
                self.memory.sample(self.batch_size)
            weights = torch.FloatTensor(weights).to(self.device)
        else:
            states, actions, rewards, next_states, dones = \
                self.memory.sample(self.batch_size)
            weights = torch.ones(self.batch_size).to(self.device)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # Current Q-values
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Target Q-values
        with torch.no_grad():
            if self.double_dqn:
                # Double DQN: use policy net to select actions, target net to evaluate
                next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            else:
                # Standard DQN
                next_q = self.target_net(next_states).max(dim=1)[0]
            
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        # Compute TD-errors for prioritized replay
        td_errors = (current_q - target_q).abs().detach().cpu().numpy()
        
        # Weighted loss
        loss = (weights * F.smooth_l1_loss(current_q, target_q, reduction='none')).mean()
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.grad_clip_norm)
        self.optimizer.step()
        
        # Update priorities if using prioritized replay
        if self.prioritized_replay:
            self.memory.update_priorities(indices, td_errors)
        
        # Soft update target network
        self._soft_update()
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        loss_value = loss.item()
        self.losses.append(loss_value)
        
        return loss_value
    
    def _soft_update(self):
        """Soft update target network weights."""
        for target_param, policy_param in zip(
            self.target_net.parameters(),
            self.policy_net.parameters()
        ):
            target_param.data.copy_(
                self.tau * policy_param.data + (1.0 - self.tau) * target_param.data
            )
    
    def save(self, filepath: str):
        """Save the agent's networks and parameters."""
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'step_count': self.step_count,
        }, filepath)
        print(f"Agent saved to {filepath}")
    
    def load(self, filepath: str):
        """Load the agent's networks and parameters."""
        if os.path.exists(filepath):
            checkpoint = torch.load(filepath, map_location=self.device)
            self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
            self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.epsilon = checkpoint['epsilon']
            self.step_count = checkpoint['step_count']
            print(f"Agent loaded from {filepath}")
        else:
            print(f"No checkpoint found at {filepath}")
    
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Get Q-values for all actions given a state."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return q_values.cpu().numpy()[0]
