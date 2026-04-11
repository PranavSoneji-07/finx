from typing import Optional
import gymnasium as gym
from gymnasium.spaces import Discrete,Box,Dict
import numpy as np


class TradeEnv(gym.Env):
    def __init__(self,df):
        super().__init__()

        self.df = df
        
        self.max_steps = len(self.df['Date'].unique()) - 1

        self.account_balance = 100000
        self.portfolio_value = 0
        self.transaction_count = 0
        self.steps = 0
        self.current_holdings = np.zeros(8, dtype=np.float32) 
        self.action_space = Box(low =0.0, high=1.0, shape=(8,), dtype=np.float32 )
        self.observation_space = Dict(
            {
               "holdings":Box(low=0.0, high=1.0, shape=(8,), dtype=np.float32),
               "context":Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32),
               "ticker":Box(low=-np.inf, high=np.inf, shape=(8,141), dtype=np.float32),
            }
        )
        
        # 128 for rag context per ticker+ 15 indicators(ohlcv,date,and market indicators) 
        # +1 for current holdings(in 0.0 - 1.0 for each ticker) and three more indicators
        # for current portflio amount and account balance , also number of transactions
        # we need to reduce this to simulate transaction fees so i understood.. that 
        
    def step(self,action):
        self.steps += 1
        
        if self.portfolio_value > 1.2*self.account_balance:
          reward += 0.1
        elif self.portfolio_value > 1.5*self.account_balance:
          reward += 0.2
        
        if self.steps >= self.max_steps:
           terminated = True
    
        truncated = False
        observation = self.get_obs()
        info = self.get_info()
        return observation,reward,terminated,truncated,info
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        self.account_balance = 100000
        self.portfolio_value = 0
        self.transaction_count = 0
        self.steps = 0

        return self.get_obs() , {}
        
    
    def get_obs(self):
        return{
            "holdings": self.current_holdings,
            "context": np.array([self.account_balance, self.transaction_count, self.portfolio_value], dtype=np.float32),
            "ticker": np.array([], dtype=np.float32),
        }
    
