"""
Technical Indicators for Step Index Trading

This module provides functions to calculate various technical indicators
that can be used as features for the trading AI.
"""

import numpy as np
from typing import Optional, Tuple


def calculate_sma(prices: np.ndarray, period: int) -> np.ndarray:
    """
    Calculate Simple Moving Average.
    
    Args:
        prices: Array of prices
        period: Number of periods for the average
        
    Returns:
        Array of SMA values (NaN for insufficient data)
    """
    if len(prices) < period:
        return np.full(len(prices), np.nan)
    
    sma = np.convolve(prices, np.ones(period) / period, mode='valid')
    # Pad the beginning with NaN
    return np.concatenate([np.full(period - 1, np.nan), sma])


def calculate_ema(prices: np.ndarray, period: int) -> np.ndarray:
    """
    Calculate Exponential Moving Average.
    
    Args:
        prices: Array of prices
        period: Number of periods for the average
        
    Returns:
        Array of EMA values
    """
    alpha = 2 / (period + 1)
    ema = np.zeros(len(prices))
    ema[0] = prices[0]
    
    for i in range(1, len(prices)):
        ema[i] = alpha * prices[i] + (1 - alpha) * ema[i - 1]
    
    return ema


def calculate_rsi(prices: np.ndarray, period: int = 14) -> np.ndarray:
    """
    Calculate Relative Strength Index.
    
    Args:
        prices: Array of prices
        period: RSI period (default 14)
        
    Returns:
        Array of RSI values (0-100)
    """
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    
    avg_gains = np.zeros(len(prices))
    avg_losses = np.zeros(len(prices))
    
    # Initial averages
    if len(gains) >= period:
        avg_gains[period] = np.mean(gains[:period])
        avg_losses[period] = np.mean(losses[:period])
        
        # Smoothed averages
        for i in range(period + 1, len(prices)):
            avg_gains[i] = (avg_gains[i - 1] * (period - 1) + gains[i - 1]) / period
            avg_losses[i] = (avg_losses[i - 1] * (period - 1) + losses[i - 1]) / period
    
    # Calculate RSI
    rs = np.divide(avg_gains, avg_losses, out=np.zeros_like(avg_gains), where=avg_losses != 0)
    rsi = 100 - (100 / (1 + rs))
    rsi[:period] = 50  # Default value for insufficient data
    
    return rsi


def calculate_bollinger_bands(
    prices: np.ndarray,
    period: int = 20,
    std_dev: float = 2.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate Bollinger Bands.
    
    Args:
        prices: Array of prices
        period: Moving average period
        std_dev: Number of standard deviations for bands
        
    Returns:
        Tuple of (upper_band, middle_band, lower_band)
    """
    middle_band = calculate_sma(prices, period)
    
    # Calculate rolling standard deviation
    std = np.zeros(len(prices))
    for i in range(period - 1, len(prices)):
        std[i] = np.std(prices[i - period + 1:i + 1])
    
    upper_band = middle_band + (std_dev * std)
    lower_band = middle_band - (std_dev * std)
    
    return upper_band, middle_band, lower_band


def calculate_macd(
    prices: np.ndarray,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate MACD (Moving Average Convergence Divergence).
    
    Args:
        prices: Array of prices
        fast_period: Fast EMA period
        slow_period: Slow EMA period
        signal_period: Signal line EMA period
        
    Returns:
        Tuple of (macd_line, signal_line, histogram)
    """
    fast_ema = calculate_ema(prices, fast_period)
    slow_ema = calculate_ema(prices, slow_period)
    
    macd_line = fast_ema - slow_ema
    signal_line = calculate_ema(macd_line, signal_period)
    histogram = macd_line - signal_line
    
    return macd_line, signal_line, histogram


def calculate_momentum(prices: np.ndarray, period: int = 10) -> np.ndarray:
    """
    Calculate price momentum.
    
    Args:
        prices: Array of prices
        period: Lookback period
        
    Returns:
        Array of momentum values
    """
    momentum = np.zeros(len(prices))
    for i in range(period, len(prices)):
        momentum[i] = prices[i] - prices[i - period]
    return momentum


def calculate_volatility(prices: np.ndarray, period: int = 20) -> np.ndarray:
    """
    Calculate rolling volatility (standard deviation of returns).
    
    Args:
        prices: Array of prices
        period: Lookback period
        
    Returns:
        Array of volatility values
    """
    returns = np.diff(prices) / prices[:-1]
    returns = np.concatenate([[0], returns])  # Pad to match length
    
    volatility = np.zeros(len(prices))
    for i in range(period, len(prices)):
        volatility[i] = np.std(returns[i - period:i])
    
    return volatility


def calculate_indicators(prices: np.ndarray) -> dict:
    """
    Calculate all technical indicators for a price series.
    
    Args:
        prices: Array of prices
        
    Returns:
        Dictionary containing all calculated indicators
    """
    # Calculate once to avoid redundant computation
    bb_upper, bb_middle, bb_lower = calculate_bollinger_bands(prices)
    macd_line, macd_signal, macd_histogram = calculate_macd(prices)
    
    return {
        'sma_10': calculate_sma(prices, 10),
        'sma_20': calculate_sma(prices, 20),
        'sma_50': calculate_sma(prices, 50),
        'ema_10': calculate_ema(prices, 10),
        'ema_20': calculate_ema(prices, 20),
        'rsi': calculate_rsi(prices),
        'bb_upper': bb_upper,
        'bb_middle': bb_middle,
        'bb_lower': bb_lower,
        'macd': macd_line,
        'macd_signal': macd_signal,
        'macd_histogram': macd_histogram,
        'momentum': calculate_momentum(prices),
        'volatility': calculate_volatility(prices),
    }


def normalize_indicator(indicator: np.ndarray, method: str = 'zscore') -> np.ndarray:
    """
    Normalize indicator values for use in machine learning.
    
    Args:
        indicator: Array of indicator values
        method: Normalization method ('zscore', 'minmax', 'robust')
        
    Returns:
        Normalized indicator array
    """
    # Handle NaN values
    valid_mask = ~np.isnan(indicator)
    if not valid_mask.any():
        return indicator
    
    result = np.zeros_like(indicator)
    valid_data = indicator[valid_mask]
    
    if method == 'zscore':
        mean = np.mean(valid_data)
        std = np.std(valid_data)
        if std > 0:
            result[valid_mask] = (valid_data - mean) / std
    elif method == 'minmax':
        min_val = np.min(valid_data)
        max_val = np.max(valid_data)
        if max_val > min_val:
            result[valid_mask] = (valid_data - min_val) / (max_val - min_val)
    elif method == 'robust':
        median = np.median(valid_data)
        q1, q3 = np.percentile(valid_data, [25, 75])
        iqr = q3 - q1
        if iqr > 0:
            result[valid_mask] = (valid_data - median) / iqr
    
    result[~valid_mask] = 0  # Replace NaN with 0
    return result
