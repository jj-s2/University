
import pandas as pd
import numpy as np
import os

class MicroGridDataGenerator:
    def __init__(self, file_path, sheet_name=0, noise_config=None):
        self.df = pd.read_excel(file_path, sheet_name=sheet_name)
        required_cols = ['WT', 'PV', 'Load']
        optional_cols = ['Buy_Price']
        for col in required_cols:
            if col not in self.df.columns:
                raise ValueError(f"Excel must contain column '{col}'")
        self.base_wt = self.df['WT'].values
        self.base_pv = self.df['PV'].values
        self.base_load = self.df['Load'].values
        if 'Buy_Price' in self.df.columns:
            self.buy_price = self.df['Buy_Price'].values
        else:
            # 如果没有提供购电价格列，使用PDF中给定的分时电价
            self.buy_price = np.array([
                0.562875, 0.562875, 0.562875, 0.562875, 0.562875, 0.562875,  # 0-5时
                0.562875, 0.562875, 0.562875, 0.562875, 0.562875, 0.562875,  # 6-11时
                0.830875, 0.830875, 0.830875, 0.830875,                      # 12-15时
                1.093375, 1.093375, 1.093375,                                # 16-18时
                0.562875, 0.562875, 0.562875,                                # 19-21时
                0.830875, 0.830875                                           # 22-23时
            ])
        self.n_days = len(self.df) // 24
        self.noise_config = noise_config

        if noise_config is not None:
            self.data = self._generate_augmented_data(noise_config)
        else:
            self.data = []
            for i in range(self.n_days):
                start = i * 24
                end = start + 24
                self.data.append({
                    'wt': self.base_wt[start:end],
                    'pv': self.base_pv[start:end],
                    'load': self.base_load[start:end]
                })

    def _generate_augmented_data(self, config, num_samples=1000):
        data = []
        for _ in range(num_samples):
            wt = self._add_noise(self.base_wt, config)
            pv = self._add_noise(self.base_pv, config)
            load = self._add_noise(self.base_load, config)
            data.append({'wt': wt, 'pv': pv, 'load': load})
        return data

    def _add_noise(self, original, config):
        scale = np.random.uniform(*config.get('scale_range', (0.9, 1.1)))
        scaled = original * scale
        shift = np.random.randint(*config.get('shift_range', (-1, 1)))
        shifted = np.roll(scaled, shift)
        noise = np.random.normal(0, config.get('noise_level', 0.05) * np.abs(shifted), size=shifted.shape)
        noisy = shifted + noise
        return np.clip(noisy, 0, None)

    def get_day(self, index):
        """按索引返回某天的数据 (wt, pv, load)"""
        day = self.data[index % len(self.data)]
        return day['wt'], day['pv'], day['load']

    def get_buy_price(self):
        """返回当前数据集的购电价格序列"""
        return self.buy_price[:24]

    def random_day(self):
        """随机返回一天的数据"""
        idx = np.random.randint(len(self.data))
        return self.get_day(idx)