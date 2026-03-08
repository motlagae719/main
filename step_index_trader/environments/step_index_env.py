"""
Step Index Trading Environment

This environment simulates Step Index price movements for training an AI trading agent.
Step Index is a synthetic index that moves in fixed steps (0.1) with equal probability
of going up or down at each tick.

The environment follows the Gymnasium interface for compatibility with RL algorithms.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Tuple, Dict, Any


class StepIndexEnv(gym.Env):
    """
    A Gymnasium environment for simulating Step Index trading.
    
    Step Index characteristics:
    - Moves in fixed steps (default: 0.1)
    - Equal probability (50/50) of going up or down
    - No market manipulation or external factors
    - Continuous 24/7 trading
    
    Actions:
    - 0: Hold (do nothing)
    - 1: Buy (open long position or close short)
    - 2: Sell (open short position or close long)
    
    Observation Space:
    - Price history (normalized)
    - Current position (long=1, neutral=0, short=-1)
    - Unrealized P&L
    - Technical indicators (moving averages, momentum, etc.)
    """
    
    metadata = {"render_modes": ["human", "rgb_array"]}
    
    # Reward/penalty constants for better maintainability
    CLOSE_WIN_BONUS = 0.1
    CLOSE_LOSS_PENALTY = -0.1
    TRADE_COST_PENALTY = -0.01
    HOLD_PENALTY = -0.001
    
    def __init__(
        self,
        initial_balance: float = 10000.0,
        step_size: float = 0.1,
        lookback_period: int = 50,
        max_steps: int = 1000,
        position_size: float = 1.0,
        spread: float = 0.001,
        render_mode: Optional[str] = None,
    ):
        """
        Initialize the Step Index trading environment.
        
        Args:
            initial_balance: Starting account balance
            step_size: Size of each price step (default 0.1 for Step Index)
            lookback_period: Number of historical prices to include in observation
            max_steps: Maximum number of steps per episode
            position_size: Size of each trade position
            spread: Bid-ask spread (simulates trading costs)
            render_mode: Rendering mode for visualization
        """
        super().__init__()
        
        self.initial_balance = initial_balance
        self.step_size = step_size
        self.lookback_period = lookback_period
        self.max_steps = max_steps
        self.position_size = position_size
        self.spread = spread
        self.render_mode = render_mode
        
        # Action space: Hold, Buy, Sell
        self.action_space = spaces.Discrete(3)
        
        # Observation space: price history + position info + indicators
        # Price history (normalized), position, unrealized PnL, balance ratio
        # + technical indicators (SMA ratio, momentum, volatility)
        obs_size = lookback_period + 6  # 6 additional features
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float32
        )
        
        # Initialize state variables
        self.reset()
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional reset options
            
        Returns:
            observation: Initial observation
            info: Additional information dictionary
        """
        super().reset(seed=seed)
        
        # Reset account state
        self.balance = self.initial_balance
        self.position = 0  # -1: short, 0: neutral, 1: long
        self.entry_price = 0.0
        self.unrealized_pnl = 0.0
        self.total_trades = 0
        self.winning_trades = 0
        self.current_step = 0
        
        # Initialize price history with random walk
        self.initial_price = 1000.0  # Starting price
        self.price_history = self._generate_initial_history()
        self.current_price = self.price_history[-1]
        
        # Track episode metrics
        self.episode_rewards = []
        self.equity_curve = [self.balance]
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def _generate_initial_history(self) -> np.ndarray:
        """Generate initial price history for the lookback period."""
        prices = [self.initial_price]
        for _ in range(self.lookback_period - 1):
            step = self.step_size if self.np_random.random() > 0.5 else -self.step_size
            new_price = max(0.1, prices[-1] + step)  # Prevent negative prices
            prices.append(new_price)
        return np.array(prices)
    
    def _simulate_step_index_movement(self) -> float:
        """
        Simulate Step Index price movement.
        
        Step Index moves in fixed steps with 50/50 probability.
        """
        direction = 1 if self.np_random.random() > 0.5 else -1
        new_price = self.current_price + (direction * self.step_size)
        return max(0.1, new_price)  # Prevent negative prices
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: 0=Hold, 1=Buy, 2=Sell
            
        Returns:
            observation: Current state observation
            reward: Reward from this step
            terminated: Whether episode ended naturally
            truncated: Whether episode was cut short
            info: Additional information
        """
        self.current_step += 1
        
        # Store previous equity for reward calculation
        prev_equity = self.balance + self.unrealized_pnl
        
        # Execute action
        reward = self._execute_action(action)
        
        # Simulate price movement
        self.current_price = self._simulate_step_index_movement()
        self.price_history = np.append(self.price_history[1:], self.current_price)
        
        # Update unrealized P&L if in position
        if self.position != 0:
            price_diff = self.current_price - self.entry_price
            self.unrealized_pnl = price_diff * self.position * self.position_size
        
        # Calculate step reward (change in equity)
        current_equity = self.balance + self.unrealized_pnl
        step_reward = (current_equity - prev_equity) / self.initial_balance * 100
        reward += step_reward
        
        self.episode_rewards.append(reward)
        self.equity_curve.append(current_equity)
        
        # Check termination conditions
        terminated = self._check_termination()
        truncated = self.current_step >= self.max_steps
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _execute_action(self, action: int) -> float:
        """
        Execute trading action and return immediate reward/penalty.
        
        Args:
            action: 0=Hold, 1=Buy, 2=Sell
            
        Returns:
            reward: Immediate reward/penalty for the action
        """
        reward = 0.0
        
        if action == 1:  # Buy
            if self.position == -1:  # Close short position
                pnl = (self.entry_price - self.current_price) * self.position_size
                pnl -= self.spread * self.current_price  # Trading cost
                self.balance += pnl
                self._record_trade(pnl)
                self.position = 0
                self.unrealized_pnl = 0.0
                reward = self.CLOSE_WIN_BONUS if pnl > 0 else self.CLOSE_LOSS_PENALTY
                
            elif self.position == 0:  # Open long position
                self.entry_price = self.current_price + (self.spread * self.current_price / 2)
                self.position = 1
                reward = self.TRADE_COST_PENALTY
                
        elif action == 2:  # Sell
            if self.position == 1:  # Close long position
                pnl = (self.current_price - self.entry_price) * self.position_size
                pnl -= self.spread * self.current_price  # Trading cost
                self.balance += pnl
                self._record_trade(pnl)
                self.position = 0
                self.unrealized_pnl = 0.0
                reward = self.CLOSE_WIN_BONUS if pnl > 0 else self.CLOSE_LOSS_PENALTY
                
            elif self.position == 0:  # Open short position
                self.entry_price = self.current_price - (self.spread * self.current_price / 2)
                self.position = -1
                reward = self.TRADE_COST_PENALTY
        
        # Small penalty for holding with no position (encourages activity)
        elif action == 0 and self.position == 0:
            reward = self.HOLD_PENALTY
            
        return reward
    
    def _record_trade(self, pnl: float):
        """Record completed trade statistics."""
        self.total_trades += 1
        if pnl > 0:
            self.winning_trades += 1
    
    def _check_termination(self) -> bool:
        """Check if episode should terminate."""
        # Terminate if account is blown (lost 50% or more)
        current_equity = self.balance + self.unrealized_pnl
        if current_equity <= self.initial_balance * 0.5:
            return True
        return False
    
    def _get_observation(self) -> np.ndarray:
        """
        Construct the observation vector.
        
        Returns:
            observation: Numpy array containing the current state
        """
        # Normalize price history (percentage change from first price)
        normalized_prices = (self.price_history - self.price_history[0]) / self.price_history[0]
        
        # Calculate technical indicators
        sma_short = np.mean(self.price_history[-10:])
        sma_long = np.mean(self.price_history[-30:])
        sma_ratio = (sma_short - sma_long) / sma_long if sma_long != 0 else 0
        
        # Momentum (rate of change)
        momentum = (self.current_price - self.price_history[-10]) / self.price_history[-10]
        
        # Volatility (standard deviation of returns)
        returns = np.diff(self.price_history) / self.price_history[:-1]
        volatility = np.std(returns) if len(returns) > 0 else 0
        
        # Build observation vector
        observation = np.concatenate([
            normalized_prices,
            [
                float(self.position),  # Current position
                self.unrealized_pnl / self.initial_balance,  # Normalized unrealized P&L
                self.balance / self.initial_balance,  # Balance ratio
                sma_ratio,  # SMA crossover signal
                momentum,  # Price momentum
                volatility,  # Recent volatility
            ]
        ]).astype(np.float32)
        
        return observation
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional environment information."""
        win_rate = self.winning_trades / self.total_trades if self.total_trades > 0 else 0
        return {
            "balance": self.balance,
            "equity": self.balance + self.unrealized_pnl,
            "position": self.position,
            "current_price": self.current_price,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "win_rate": win_rate,
            "step": self.current_step,
        }
    
    def render(self):
        """Render the environment state."""
        if self.render_mode == "human":
            info = self._get_info()
            print(f"Step: {info['step']} | Price: {info['current_price']:.2f} | "
                  f"Position: {info['position']} | Equity: {info['equity']:.2f} | "
                  f"Win Rate: {info['win_rate']:.2%}")
    
    def close(self):
        """Clean up resources."""
        pass


# Factory function for easy environment creation
def make_step_index_env(**kwargs) -> StepIndexEnv:
    """Create a Step Index trading environment with given parameters."""
    return StepIndexEnv(**kwargs)
