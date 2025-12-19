import gymnasium as gym
from collections import deque
import pickle
import numpy as np
class NormalizeWrapper(gym.Wrapper):
    def __init__(self, env, vec_stats_path, frame_stack=1):
        super().__init__(env)
        with open(vec_stats_path, 'rb') as f:
            data = pickle.load(f)
        
        if isinstance(data, dict):
            self.obs_rms_mean = data["obs_rms"].mean
            self.obs_rms_var = data["obs_rms"].var
            self.epsilon = data.get("epsilon", 1e-8)
            self.clip_obs = data.get("clip_obs", 10.0)
        else:
            self.obs_rms_mean = data.obs_rms.mean
            self.obs_rms_var = data.obs_rms.var
            self.epsilon = data.epsilon
            self.clip_obs = data.clip_obs
        
        self.frame_stack = frame_stack
        stats_size = self.obs_rms_mean.shape[0]
        env_obs_size = env.observation_space.shape[0]
        
        if stats_size == env_obs_size * frame_stack and frame_stack > 1:
            self.normalize_after_stack = True
        elif stats_size == env_obs_size: 
            self.normalize_after_stack = False
        else: 
            self.normalize_after_stack = (stats_size > env_obs_size)
    
    def normalize_obs(self, obs):
        if obs.shape[0] != self.obs_rms_mean.shape[0]:
            return obs
        obs = (obs - self.obs_rms_mean) / np.sqrt(self.obs_rms_var + self.epsilon)
        if self.clip_obs > 0:
            obs = np.clip(obs, -self.clip_obs, self.clip_obs)
        return obs.astype(np.float32)
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if not self.normalize_after_stack:
            obs = self.normalize_obs(obs)
        return obs, info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if not self.normalize_after_stack:
            obs = self.normalize_obs(obs)
        return obs, reward, terminated, truncated, info


class FrameStackWrapper(gym.Wrapper):
    def __init__(self, env, n_stack=3, normalize_wrapper=None):
        super().__init__(env)
        self.n_stack = n_stack
        self.frames = deque(maxlen=n_stack)
        self.normalize_wrapper = normalize_wrapper
        low = np.repeat(env.observation_space.low, n_stack, axis=0)
        high = np.repeat(env.observation_space.high, n_stack, axis=0)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=env.observation_space.dtype)
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.n_stack):
            self.frames.append(obs)
        stacked = np.concatenate(list(self.frames), axis=0)
        if self.normalize_wrapper and self.normalize_wrapper.normalize_after_stack:
            stacked = self.normalize_wrapper.normalize_obs(stacked)
        return stacked, info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        stacked = np.concatenate(list(self.frames), axis=0)
        if self.normalize_wrapper and self.normalize_wrapper.normalize_after_stack:
            stacked = self.normalize_wrapper.normalize_obs(stacked)
        return stacked, reward, terminated, truncated, info

