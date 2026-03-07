"""
Pytest配置和共享fixture
"""

import pytest
import numpy as np


@pytest.fixture
def mock_weather_data():
    """提供模拟气象数据"""
    return {
        'temperature': np.random.randn(24) * 10 + 20,
        'wind_speed': np.random.randn(24) * 5 + 10,
        'solar_radiation': np.random.rand(24) * 1000,
    }


@pytest.fixture
def mock_microgrid_config():
    """提供模拟微电网配置"""
    return {
        'wt_max': 0.4,
        'pv_max': 0.5,
        'load_max': 0.6,
        'soc_min': 0.2,
        'soc_max': 0.8,
        'dg_max': 0.5,
    }
