"""
Trading Agent Wrapper

This module provides a high-level trading agent interface that wraps
the DQN agent and provides additional trading-specific functionality.
"""

import numpy as np
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum

from .dqn_agent import DQNAgent


class Position(Enum):
    """Trading position types."""
    SHORT = -1
    NEUTRAL = 0
    LONG = 1


class Action(Enum):
    """Trading actions."""
    HOLD = 0
    BUY = 1
    SELL = 2


@dataclass
class TradeRecord:
    """Record of a completed trade."""
    entry_price: float
    exit_price: float
    position_type: Position
    entry_time: int
    exit_time: int
    pnl: float
    
    @property
    def duration(self) -> int:
        return self.exit_time - self.entry_time
    
    @property
    def is_winner(self) -> bool:
        return self.pnl > 0


@dataclass
class TradingStats:
    """Trading performance statistics."""
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: float = 0.0
    max_drawdown: float = 0.0
    trades: List[TradeRecord] = field(default_factory=list)
    
    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.winning_trades / self.total_trades
    
    @property
    def average_pnl(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.total_pnl / self.total_trades
    
    @property
    def profit_factor(self) -> float:
        gross_profit = sum(t.pnl for t in self.trades if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in self.trades if t.pnl < 0))
        if gross_loss == 0:
            return float('inf') if gross_profit > 0 else 0.0
        return gross_profit / gross_loss
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'win_rate': self.win_rate,
            'total_pnl': self.total_pnl,
            'average_pnl': self.average_pnl,
            'profit_factor': self.profit_factor,
            'max_drawdown': self.max_drawdown,
        }


class TradingAgent:
    """
    High-level trading agent for Step Index.
    
    This agent wraps the DQN agent and provides:
    - Trade management and tracking
    - Risk management
    - Performance analytics
    - Market analysis
    """
    
    def __init__(
        self,
        state_size: int,
        initial_balance: float = 10000.0,
        risk_per_trade: float = 0.02,  # 2% risk per trade
        max_position_size: float = 0.1,  # 10% of balance
        stop_loss_pct: float = 0.02,  # 2% stop loss
        take_profit_pct: float = 0.04,  # 4% take profit
        **dqn_kwargs
    ):
        """
        Initialize the trading agent.
        
        Args:
            state_size: Size of state observation
            initial_balance: Starting account balance
            risk_per_trade: Maximum risk per trade as percentage
            max_position_size: Maximum position size as percentage
            stop_loss_pct: Stop loss percentage
            take_profit_pct: Take profit percentage
            **dqn_kwargs: Additional arguments for DQN agent
        """
        self.dqn_agent = DQNAgent(state_size=state_size, **dqn_kwargs)
        
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.risk_per_trade = risk_per_trade
        self.max_position_size = max_position_size
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        
        # Position tracking
        self.current_position = Position.NEUTRAL
        self.entry_price = 0.0
        self.entry_time = 0
        self.current_step = 0
        
        # Statistics
        self.stats = TradingStats()
        self.equity_curve = [initial_balance]
        self.peak_equity = initial_balance
    
    def reset(self):
        """Reset the agent for a new episode."""
        self.balance = self.initial_balance
        self.current_position = Position.NEUTRAL
        self.entry_price = 0.0
        self.entry_time = 0
        self.current_step = 0
        self.stats = TradingStats()
        self.equity_curve = [self.initial_balance]
        self.peak_equity = self.initial_balance
    
    def get_action(
        self,
        state: np.ndarray,
        current_price: float,
        training: bool = True
    ) -> int:
        """
        Get trading action with risk management overlay.
        
        Args:
            state: Current state observation
            current_price: Current market price
            training: Whether in training mode
            
        Returns:
            Action to take (0=Hold, 1=Buy, 2=Sell)
        """
        # Get base action from DQN
        action = self.dqn_agent.select_action(state, training)
        
        # Apply risk management rules during inference
        if not training and self.current_position != Position.NEUTRAL:
            # Check stop loss
            if self._check_stop_loss(current_price):
                return self._get_close_action()
            
            # Check take profit
            if self._check_take_profit(current_price):
                return self._get_close_action()
        
        return action
    
    def _check_stop_loss(self, current_price: float) -> bool:
        """Check if stop loss should be triggered."""
        if self.current_position == Position.LONG:
            return current_price <= self.entry_price * (1 - self.stop_loss_pct)
        elif self.current_position == Position.SHORT:
            return current_price >= self.entry_price * (1 + self.stop_loss_pct)
        return False
    
    def _check_take_profit(self, current_price: float) -> bool:
        """Check if take profit should be triggered."""
        if self.current_position == Position.LONG:
            return current_price >= self.entry_price * (1 + self.take_profit_pct)
        elif self.current_position == Position.SHORT:
            return current_price <= self.entry_price * (1 - self.take_profit_pct)
        return False
    
    def _get_close_action(self) -> int:
        """Get action to close current position."""
        if self.current_position == Position.LONG:
            return Action.SELL.value
        elif self.current_position == Position.SHORT:
            return Action.BUY.value
        return Action.HOLD.value
    
    def execute_action(self, action: int, current_price: float):
        """
        Execute a trading action and update internal state.
        
        Args:
            action: Action to execute
            current_price: Current market price
        """
        self.current_step += 1
        
        if action == Action.BUY.value:
            if self.current_position == Position.SHORT:
                # Close short position
                self._close_position(current_price)
            elif self.current_position == Position.NEUTRAL:
                # Open long position
                self._open_position(Position.LONG, current_price)
                
        elif action == Action.SELL.value:
            if self.current_position == Position.LONG:
                # Close long position
                self._close_position(current_price)
            elif self.current_position == Position.NEUTRAL:
                # Open short position
                self._open_position(Position.SHORT, current_price)
        
        # Update equity curve
        equity = self.balance + self._calculate_unrealized_pnl(current_price)
        self.equity_curve.append(equity)
        
        # Update peak and drawdown
        if equity > self.peak_equity:
            self.peak_equity = equity
        else:
            drawdown = (self.peak_equity - equity) / self.peak_equity
            self.stats.max_drawdown = max(self.stats.max_drawdown, drawdown)
    
    def _open_position(self, position_type: Position, price: float):
        """Open a new position."""
        self.current_position = position_type
        self.entry_price = price
        self.entry_time = self.current_step
    
    def _close_position(self, exit_price: float):
        """Close current position and record the trade."""
        if self.current_position == Position.NEUTRAL:
            return
        
        # Calculate P&L
        if self.current_position == Position.LONG:
            pnl = exit_price - self.entry_price
        else:  # SHORT
            pnl = self.entry_price - exit_price
        
        # Update balance
        self.balance += pnl
        
        # Record trade
        trade = TradeRecord(
            entry_price=self.entry_price,
            exit_price=exit_price,
            position_type=self.current_position,
            entry_time=self.entry_time,
            exit_time=self.current_step,
            pnl=pnl
        )
        self.stats.trades.append(trade)
        self.stats.total_trades += 1
        self.stats.total_pnl += pnl
        
        if pnl > 0:
            self.stats.winning_trades += 1
        else:
            self.stats.losing_trades += 1
        
        # Reset position
        self.current_position = Position.NEUTRAL
        self.entry_price = 0.0
    
    def _calculate_unrealized_pnl(self, current_price: float) -> float:
        """Calculate unrealized P&L for current position."""
        if self.current_position == Position.NEUTRAL:
            return 0.0
        elif self.current_position == Position.LONG:
            return current_price - self.entry_price
        else:  # SHORT
            return self.entry_price - current_price
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Store a transition in the replay buffer."""
        self.dqn_agent.store_transition(state, action, reward, next_state, done)
    
    def learn(self) -> Optional[float]:
        """Perform one learning step."""
        return self.dqn_agent.learn()
    
    def save(self, filepath: str):
        """Save the agent."""
        self.dqn_agent.save(filepath)
    
    def load(self, filepath: str):
        """Load the agent."""
        self.dqn_agent.load(filepath)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get trading statistics."""
        return self.stats.to_dict()
    
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Get Q-values for current state."""
        return self.dqn_agent.get_q_values(state)
    
    @property
    def epsilon(self) -> float:
        """Current exploration rate."""
        return self.dqn_agent.epsilon
