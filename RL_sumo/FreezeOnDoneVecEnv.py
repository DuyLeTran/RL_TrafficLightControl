"""
Custom VecEnv wrapper that FREEZES environments when done instead of auto-resetting.
Perfect for comparison dashboards where you want to see final results side-by-side.
"""

import numpy as np
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper
from typing import Any, Dict, List, Optional, Tuple, Union


class FreezeOnDoneVecEnv(VecEnvWrapper):
    """
    VecEnv wrapper that freezes environments when they finish instead of resetting.
    
    When an environment returns done=True:
    - Stores its final observation and info
    - Returns dummy actions (0) for that env
    - Keeps returning the same frozen state until ALL envs are done
    
    Usage:
        envs = SubprocVecEnv([env_factory_1, env_factory_2])
        envs = FreezeOnDoneVecEnv(envs)
    """
    
    def __init__(self, venv: VecEnv):
        super().__init__(venv)
        
        self.frozen_states = [None] * self.num_envs  # Store frozen obs
        self.frozen_infos = [{}] * self.num_envs     # Store frozen info
        self.is_frozen = [False] * self.num_envs     # Track which envs are frozen
        self.all_done = False                         # Flag when ALL envs done
        
    def reset(self):
        """Reset all environments and clear frozen states"""
        self.frozen_states = [None] * self.num_envs
        self.frozen_infos = [{}] * self.num_envs
        self.is_frozen = [False] * self.num_envs
        self.all_done = False
        return self.venv.reset()
    
    def step_async(self, actions: np.ndarray):
        """
        Override actions for frozen environments.
        Frozen envs get action=0 (do nothing).
        """
        if self.all_done:
            # All envs frozen - send dummy actions
            actions = np.zeros(self.num_envs, dtype=actions.dtype)
        else:
            # Replace actions for frozen envs with 0 (no-op)
            actions = np.array(actions)
            for i, frozen in enumerate(self.is_frozen):
                if frozen:
                    actions[i] = 0
        
        self.venv.step_async(actions)
    
    def step_wait(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
        """
        Get results from envs, but return frozen state for finished envs.
        """
        obs, rewards, dones, infos = self.venv.step_wait()
        
        # Process each environment
        for i in range(self.num_envs):
            if self.is_frozen[i]:
                # Already frozen - keep returning frozen state
                obs[i] = self.frozen_states[i]
                rewards[i] = 0.0
                dones[i] = False  # ⭐ CRITICAL: Keep reporting False to prevent reset
                infos[i] = self.frozen_infos[i]
                
            elif dones[i]:
                # Just finished - freeze it now
                print(f"🧊 Environment {i} FROZEN (finished)")
                self.frozen_states[i] = obs[i].copy()
                self.frozen_infos[i] = infos[i].copy()
                self.is_frozen[i] = True
                
                # Mark as completed in info for dashboard
                infos[i]['_frozen'] = True
                infos[i]['_env_index'] = i
                
                # Keep done=True this ONE time to trigger dashboard logic
                # Next step will return done=False
        
        # Check if ALL environments are frozen
        if all(self.is_frozen) and not self.all_done:
            print("🎯 ALL ENVIRONMENTS FROZEN - Comparison ready!")
            self.all_done = True
        
        return obs, rewards, dones, infos
    
    def get_frozen_status(self) -> List[bool]:
        """Check which environments are frozen"""
        return self.is_frozen.copy()
    
    def is_all_done(self) -> bool:
        """Check if all environments are finished"""
        return self.all_done


class DualSimulationVecEnv(VecEnv):
    """
    Custom VecEnv for running exactly 2 simulations in parallel with GUI support.
    Optimized for comparison dashboards.
    """
    
    def __init__(self, env_fns: List[callable], start_method: Optional[str] = None):
        """
        Args:
            env_fns: List of 2 environment factory functions
            start_method: 'spawn' for Windows, 'fork' for Linux
        """
        if len(env_fns) != 2:
            raise ValueError("DualSimulationVecEnv requires exactly 2 environments")
        
        # Create environments directly (no subprocess)
        self.envs = [fn() for fn in env_fns]
        
        # Get observation and action spaces from first env
        observation_space = self.envs[0].observation_space
        action_space = self.envs[0].action_space
        
        super().__init__(len(self.envs), observation_space, action_space)
        
        self.frozen_states = [None, None]
        self.frozen_infos = [{}, {}]
        self.is_frozen = [False, False]
    
    def reset(self) -> np.ndarray:
        """Reset both environments"""
        self.frozen_states = [None, None]
        self.frozen_infos = [{}, {}]
        self.is_frozen = [False, False]
        
        obs = []
        for env in self.envs:
            result = env.reset()
            # Handle both (obs, info) and obs return formats
            if isinstance(result, tuple):
                obs.append(result[0])
            else:
                obs.append(result)
        
        return np.array(obs)
    
    def step_async(self, actions: np.ndarray):
        """Store actions to be executed"""
        self.actions = actions
    
    def step_wait(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
        """Execute steps and handle freezing logic"""
        obs_list = []
        rewards_list = []
        dones_list = []
        infos_list = []
        
        for i, env in enumerate(self.envs):
            if self.is_frozen[i]:
                # Return frozen state
                obs_list.append(self.frozen_states[i])
                rewards_list.append(0.0)
                dones_list.append(False)
                infos_list.append(self.frozen_infos[i])
            else:
                # Execute step
                obs, reward, done, truncated, info = env.step(self.actions[i])
                
                if done:
                    # Freeze this environment
                    print(f"🧊 Environment {i} FROZEN")
                    self.frozen_states[i] = obs
                    self.frozen_infos[i] = info.copy()
                    self.frozen_infos[i]['_frozen'] = True
                    self.is_frozen[i] = True
                
                obs_list.append(obs)
                rewards_list.append(reward)
                dones_list.append(done)
                infos_list.append(info)
        
        return (
            np.array(obs_list),
            np.array(rewards_list),
            np.array(dones_list),
            infos_list
        )
    
    def close(self):
        """Close both environments"""
        for env in self.envs:
            env.close()
    
    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
    
    def get_attr(self, attr_name, indices=None):
        if indices is None:
            indices = range(self.num_envs)
        return [getattr(self.envs[i], attr_name) for i in indices]
    
    def set_attr(self, attr_name, value, indices=None):
        if indices is None:
            indices = range(self.num_envs)
        for i in indices:
            setattr(self.envs[i], attr_name, value)
    
    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        if indices is None:
            indices = range(self.num_envs)
        return [
            getattr(self.envs[i], method_name)(*method_args, **method_kwargs)
            for i in indices
        ]


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    """
    Example: Compare baseline vs AI traffic control
    """
    from stable_baselines3.common.vec_env import SubprocVecEnv
    
    # Option 1: Use FreezeOnDoneVecEnv with SubprocVecEnv (TRUE parallel)
    def make_env_1():
        from utils.env import SumoEnv
        return SumoEnv(
            sumocfg_path="config.sumocfg",
            gui=True,
            base_line_test=True
        )
    
    def make_env_2():
        from utils.env import SumoEnv
        return SumoEnv(
            sumocfg_path="config.sumocfg",
            gui=True,
            base_line_test=False
        )
    
    # Create parallel envs
    envs = SubprocVecEnv([make_env_1, make_env_2])
    envs = FreezeOnDoneVecEnv(envs)  # ⭐ Wrap with freeze logic
    
    # Run until both finish
    obs = envs.reset()
    while not envs.is_all_done():
        actions = [0, 1]  # baseline action, AI action
        obs, rewards, dones, infos = envs.step(actions)
        
        # Check for newly frozen envs
        for i, info in enumerate(infos):
            if info.get('_frozen'):
                print(f"✅ Env {i} finished! Final metrics: {info}")
    
    print("🏁 Both simulations complete - compare results!")
    envs.close()