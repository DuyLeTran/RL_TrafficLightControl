import os
import argparse
import multiprocessing
from pathlib import Path
import time

import gymnasium as gym
from stable_baselines3 import PPO, DQN, A2C
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnvWrapper
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
import json
from typing import Callable
import numpy as np

from utils.env import SumoEnv  
from utils.checkpointcallback import CustomCheckpointCallback


# ==============================
# FIX: Combined FrameStack + Normalize that handles terminal_observation correctly
# ==============================
class FixedVecFrameStackNormalize(VecEnvWrapper):
    """
    Combined VecFrameStack + VecNormalize với fix cho terminal_observation.
    Thứ tự: stack TRƯỚC, normalize SAU - và cả hai đều xử lý terminal_observation.
    """
    def __init__(self, venv, n_stack=3, norm_obs=True, norm_reward=True, 
                 clip_obs=10.0, clip_reward=10.0, gamma=0.99, epsilon=1e-8):
        self.n_stack = n_stack
        self.norm_obs = norm_obs
        self.norm_reward = norm_reward
        self.clip_obs = clip_obs
        self.clip_reward = clip_reward
        self.gamma = gamma
        self.epsilon = epsilon
        self.training = True
        
        wrapped_obs_space = venv.observation_space
        self.base_shape = wrapped_obs_space.shape
        
        # Stacked observation shape
        stacked_shape = (wrapped_obs_space.shape[0] * n_stack,)
        
        # Initialize frame stack buffer
        self.stackedobs = np.zeros((venv.num_envs,) + stacked_shape, dtype=np.float32)
        
        # Running mean/std for normalization (trên stacked obs)
        from stable_baselines3.common.running_mean_std import RunningMeanStd
        self.obs_rms = RunningMeanStd(shape=stacked_shape)
        self.ret_rms = RunningMeanStd(shape=())
        self.returns = np.zeros(venv.num_envs)
        
        # Observation space sau khi stack
        observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=stacked_shape,
            dtype=np.float32
        )
        
        super().__init__(venv, observation_space=observation_space)
        print(f"✅ FixedVecFrameStackNormalize initialized:")
        print(f"   Base shape: {self.base_shape}")
        print(f"   Stacked shape: {stacked_shape}")
    
    def reset(self, **kwargs):
        obs = self.venv.reset(**kwargs)
        
        if isinstance(obs, tuple):
            observation, info = obs
        else: 
            observation = obs
            info = [{} for _ in range(self.num_envs)]
        
        # Stack: lặp observation n_stack lần
        observation = np.asarray(observation, dtype=np.float32)
        for i in range(self.n_stack):
            start_idx = i * self.base_shape[0]
            end_idx = (i + 1) * self.base_shape[0]
            self.stackedobs[:, start_idx:end_idx] = observation
        
        # Normalize stacked observation
        if self.norm_obs:
            if self.training:
                self.obs_rms.update(self.stackedobs)
            normalized_obs = self._normalize_obs(self.stackedobs)
        else:
            normalized_obs = self.stackedobs.copy()
        
        self.returns = np.zeros(self.num_envs)
        
        if isinstance(obs, tuple):
            return normalized_obs, info
        return normalized_obs
    
    def step_wait(self):
        observations, rewards, dones, infos = self.venv.step_wait()
        observations = np.asarray(observations, dtype=np.float32)
        
        # Roll stack và thêm observation mới
        self.stackedobs = np.roll(self.stackedobs, shift=-self.base_shape[0], axis=1)
        self.stackedobs[:, -self.base_shape[0]:] = observations
        
        # Handle terminal_observation TRƯỚC KHI normalize
        for i, (done, info) in enumerate(zip(dones, infos)):
            if done and "terminal_observation" in info: 
                terminal_obs = np.asarray(info["terminal_observation"], dtype=np.float32)
                
                # Stack terminal observation
                terminal_stack = self.stackedobs[i].copy()
                terminal_stack = np.roll(terminal_stack, shift=-self.base_shape[0])
                terminal_stack[-self.base_shape[0]:] = terminal_obs
                
                # Normalize terminal stacked observation
                if self.norm_obs:
                    terminal_stack = self._normalize_obs(terminal_stack.reshape(1, -1))[0]
                
                info["terminal_observation"] = terminal_stack
        
        # Update running stats và normalize
        if self.norm_obs:
            if self.training:
                self.obs_rms.update(self.stackedobs)
            normalized_obs = self._normalize_obs(self.stackedobs)
        else:
            normalized_obs = self.stackedobs.copy()
        
        # Normalize rewards
        if self.norm_reward:
            self.returns = self.returns * self.gamma + rewards
            if self.training:
                self.ret_rms.update(self.returns)
            rewards = np.clip(rewards / np.sqrt(self.ret_rms.var + self.epsilon), 
                            -self.clip_reward, self.clip_reward)
        
        # Reset returns for done environments
        self.returns[dones] = 0
        
        return normalized_obs, rewards, dones, infos
    
    def _normalize_obs(self, obs):
        """Normalize observations"""
        normalized = (obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.epsilon)
        return np.clip(normalized, -self.clip_obs, self.clip_obs).astype(np.float32)
    
    def get_original_obs(self):
        """Return unnormalized stacked observations"""
        return self.stackedobs.copy()
    
    @staticmethod
    def load(load_path, venv, **kwargs):
        """Load saved normalization stats"""
        import pickle
        with open(load_path, "rb") as f:
            data = pickle.load(f)
        
        # Get n_stack from saved data or default
        n_stack = data.get("n_stack", 3)
        
        vec_normalize = FixedVecFrameStackNormalize(venv, n_stack=n_stack, **kwargs)
        vec_normalize.obs_rms = data["obs_rms"]
        vec_normalize.ret_rms = data["ret_rms"]
        vec_normalize.clip_obs = data.get("clip_obs", 10.0)
        vec_normalize.clip_reward = data.get("clip_reward", 10.0)
        vec_normalize.epsilon = data.get("epsilon", 1e-8)
        
        return vec_normalize
    
    def save(self, save_path):
        """Save normalization stats"""
        import pickle
        data = {
            "obs_rms": self.obs_rms,
            "ret_rms": self.ret_rms,
            "clip_obs": self.clip_obs,
            "clip_reward": self.clip_reward,
            "epsilon": self.epsilon,
            "n_stack": self.n_stack,
        }
        with open(save_path, "wb") as f:
            pickle.dump(data, f)


# ==============================
# WRAPPER cho single env
# ==============================
class ObservationWrapper(gym.Wrapper):
    """Đảm bảo observation có đúng dtype"""
    def __init__(self, env):
        super().__init__(env)
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obs = np.asarray(obs, dtype=np.float32).flatten()
        return obs, info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs = np.asarray(obs, dtype=np.float32).flatten()
        return obs, reward, terminated, truncated, info


# ==============================
# Custom Callback để save VecNormalize stats cùng với checkpoint
# ==============================
class VecNormalizeSaveCallback(BaseCallback):
    """
    Callback để lưu VecNormalize stats khi CustomCheckpointCallback lưu model.
    Hoạt động song song với CustomCheckpointCallback.
    """
    def __init__(self, save_freq, name_prefix, vecnormalize_path, verbose=0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.name_prefix = name_prefix
        self.vecnormalize_path = vecnormalize_path
        os.makedirs(self.vecnormalize_path, exist_ok=True)
    
    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            # Lấy env wrapper
            env = self.training_env
            
            # Kiểm tra xem có phải FixedVecFrameStackNormalize không
            if hasattr(env, 'save') and isinstance(env, FixedVecFrameStackNormalize):
                stats_path = os.path.join(
                    self.vecnormalize_path,
                    f"{self.name_prefix}_vecnormalize_{self.num_timesteps}_steps.pkl"
                )
                env.save(stats_path)
                if self.verbose > 0:
                    print(f"📊 Đã lưu VecNormalize stats: {stats_path}")
        
        return True


# ==============================
# Tensorboard Callback
# ==============================
class TensorboardCallback(BaseCallback):
    def __init__(self, log_freq=1000, verbose=0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.step_count = 0
    
    def _on_step(self) -> bool:
        self.step_count += 1
        if self.step_count % self.log_freq == 0:
            if hasattr(self.model, 'logger') and self.model.logger is not None:
                self.model.logger.dump(step=self.num_timesteps)
        return True


# ==============================
# Parse arguments
# ==============================
parser = argparse.ArgumentParser()
parser.add_argument("--algo", type=str, default="A2C")
parser.add_argument("--log_name", type=str, default="A2C")
parser.add_argument("--steps", type=int, default=1000000)
parser.add_argument("--device", type=str, default="cuda")
parser.add_argument("--save_freq_timesteps", type=int, default=10000)
parser.add_argument("--seed", type=int, default=30500)
parser.add_argument("--gui", action="store_true")
parser.add_argument("--NUM_ENVS", type=int, default=1)
parser.add_argument("--clustering", action="store_true")
parser.add_argument("--log_each_step", action="store_true")
parser.add_argument("--is_test", type=bool, default=False)
parser.add_argument("--weight_for_scenes", type=json.loads, default=[0.3, 0.3, 0.3])
parser.add_argument("--period_start_at", type=int, default=0)
parser.add_argument("--no-random-clustering", dest="random_in_clustering", action="store_false")
parser.add_argument("--enable_dashboard", action="store_true")
parser.add_argument("--n_stack", type=int, default=3)
parser.add_argument("--fresh_start", action="store_true")
parser.set_defaults(random_in_clustering=True)
args = parser.parse_args()

# ==============================
# Paths
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUMOCFG_PATH = os.path.join(BASE_DIR, "utils", "environments", "edited_env", "env.sumocfg")
TLS_ID = "J25"
LOG_DIR = f"logs/{args.log_name}/"
CALLBACKS_DIR = os.path.join(LOG_DIR, "callbacks/")

print(f"📍 Project directory: {BASE_DIR}")
print(f"📍 SUMO config path: {SUMOCFG_PATH}")

if not os.path.exists(SUMOCFG_PATH):
    print(f"\n❌ ERROR: SUMO config file không tồn tại!")
    exit(1)


def linear_schedule(initial_value: float) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return func


# ==============================
# ENV MAKER CLASS  
# ==============================
class EnvMaker:
    def __init__(self, rank, seed, sumocfg_path, tls_id, gui, num_envs, log_dir):
        self.rank = rank
        self.seed = seed
        self.sumocfg_path = sumocfg_path
        self.tls_id = tls_id
        self.gui = gui
        self.num_envs = num_envs
        self.log_dir = log_dir
    
    def __call__(self):
        time.sleep(self.rank * 0.3)
        port_seed = self.rank + self.seed * self.num_envs
        show_gui = self.gui and (self.rank == 1)
        
        if show_gui:
            print(f"🖥️  Environment {self.rank}: GUI enabled")
        else:
            print(f"⚙️  Environment {self.rank}: Headless mode")
        
        monitor_log_dir = os.path.join(self.log_dir, f"monitor/monitor_{port_seed}")
        os.makedirs(monitor_log_dir, exist_ok=True)
        
        env = SumoEnv(
            sumocfg_path=self.sumocfg_path,
            tls_id=self.tls_id,
            gui=show_gui,
            port_seed=port_seed,
            clustering=args.clustering,
            log_each_step=args.log_each_step,
            is_test=args.is_test,
            period_start_at=args.period_start_at,
            random=args.random_in_clustering,
            weight_for_scenes=args.weight_for_scenes
        )
        
        env = ObservationWrapper(env)
        env = Monitor(env, monitor_log_dir)
        
        return env


# ==============================
# Main training
# ==============================
def train():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CALLBACKS_DIR, exist_ok=True)

    print(f"\n🚦 Training {args.algo} ...")
    print("----------------------------------")

    env_fns = [
        EnvMaker(
            rank=i,
            seed=args.seed,
            sumocfg_path=SUMOCFG_PATH,
            tls_id=TLS_ID,
            gui=args.gui,
            num_envs=args.NUM_ENVS,
            log_dir=LOG_DIR
        )
        for i in range(1, args.NUM_ENVS + 1)
    ]
    
    if args.gui and args.NUM_ENVS > 1:
        print(f"\n🖥️  GUI Mode: Only environment #1 will show GUI")
    elif args.gui:
        print(f"\n🖥️  GUI Mode: Single environment with GUI")
    else:
        print(f"\n⚙️  Headless Mode: All {args.NUM_ENVS} environments run without GUI")
    
    # ========== BƯỚC 1: TẠO VECTORIZED ENV ==========
    if args.NUM_ENVS == 1:
        print("ℹ️  Using DummyVecEnv (single environment)")
        env = DummyVecEnv(env_fns)
    else:
        print(f"ℹ️  Using SubprocVecEnv ({args.NUM_ENVS} parallel environments)")
        env = SubprocVecEnv(env_fns, start_method='spawn')
    
    base_obs_shape = env.observation_space.shape[0]
    print(f"📐 Base observation shape: {base_obs_shape}")
    
    # ========== BƯỚC 2: COMBINED FRAMESTACK + NORMALIZE ==========
    vecnormalize_dir = Path(CALLBACKS_DIR) / "vecnormalize_stats"
    last_vecnormalize = None
    
    if not args.fresh_start and vecnormalize_dir.exists():
        vecnormalize_files = list(vecnormalize_dir.glob(f"{args.algo}_sumo_vecnormalize_*.pkl"))
        if vecnormalize_files:
            def extract_step(path):
                try:
                    return int(path.stem.split('_')[-2])
                except:
                    return 0
            
            sorted_files = sorted(vecnormalize_files, key=extract_step, reverse=True)
            
            for f in sorted_files:
                try:
                    import pickle
                    with open(f, 'rb') as pf:
                        data = pickle.load(pf)
                    # Check if it has n_stack (new format)
                    if "n_stack" in data: 
                        stats_shape = data["obs_rms"].mean.shape[0]
                        expected_shape = base_obs_shape * args.n_stack
                        if stats_shape == expected_shape:
                            last_vecnormalize = f
                            print(f"✅ Found compatible stats: {f.name}")
                            break
                except Exception as e:
                    print(f"⚠️ Could not load {f.name}: {e}")
                    continue

    if last_vecnormalize: 
        try:
            env = FixedVecFrameStackNormalize.load(
                str(last_vecnormalize), 
                env,
                norm_obs=True, 
                norm_reward=True, 
                clip_reward=10.0
            )
            env.training = True
            print(f"✅ Loaded stats from: {last_vecnormalize.name}")
        except Exception as e:
            print(f"⚠️ Failed to load stats: {e}")
            env = FixedVecFrameStackNormalize(
                env, n_stack=args.n_stack,
                norm_obs=True, norm_reward=True, clip_reward=10.0
            )
    else:
        print("🆕 Creating new FixedVecFrameStackNormalize")
        env = FixedVecFrameStackNormalize(
            env, n_stack=args.n_stack,
            norm_obs=True, norm_reward=True, clip_reward=10.0
        )

    algo_dict = {"PPO": PPO, "DQN": DQN, "A2C": A2C}
    if args.algo not in algo_dict:
        raise ValueError(f"❌ Thuật toán '{args.algo}' không hỗ trợ.")
    
    algo_class = algo_dict[args.algo]
    
    final_obs_shape = env.observation_space.shape
    print(f"\n🔍 Environment Info:")
    print(f"   Base observation shape: {base_obs_shape}")
    print(f"   After FrameStack+Normalize: {final_obs_shape}")
    print(f"   Action space: {env.action_space}")
    print()

    # Tìm checkpoint
    checkpoint_dir = Path(CALLBACKS_DIR) / "checkpoints"
    last_checkpoint = None
    
    if not args.fresh_start and checkpoint_dir.exists():
        checkpoints = list(checkpoint_dir.glob(f"{args.algo}_sumo_*.zip"))
        if checkpoints:
            def extract_step(path):
                try: 
                    return int(path.stem.split('_')[-2])
                except:
                    return 0
            
            sorted_checkpoints = sorted(checkpoints, key=extract_step, reverse=True)
            
            for cp in sorted_checkpoints:
                try:
                    temp_model = algo_class.load(cp, device='cpu')
                    if temp_model.observation_space.shape == final_obs_shape:
                        last_checkpoint = cp
                        print(f"✅ Found compatible checkpoint: {cp.name}")
                        del temp_model
                        break
                    del temp_model
                except: 
                    continue

    initial_lr = 7e-4

    if last_checkpoint:
        print(f"➡️  Loading model from {last_checkpoint.name}...")
        model = algo_class.load(
            last_checkpoint,
            env=env,
            custom_objects={
                "learning_rate": linear_schedule(initial_lr),
                "lr_schedule": linear_schedule(initial_lr),
                "clip_range": lambda _: 0.2
            },
            device=args.device,
            tensorboard_log=os.path.join(LOG_DIR, "tensorboard/"),
            learning_rate=linear_schedule(initial_lr)
        )
        print(f"✅ Model loaded successfully")
    else:
        print("\n🆕 Creating new model...")
        model = algo_class(
            "MlpPolicy",
            env,
            tensorboard_log=os.path.join(LOG_DIR, "tensorboard/"),
            learning_rate=linear_schedule(initial_lr),
            device=args.device,
            verbose=1,
            seed=args.seed,
        )

    # ========== CALLBACKS ==========
    save_freq_n_calls = max(1, args.save_freq_timesteps)

    checkpoint_path = os.path.join(CALLBACKS_DIR, "checkpoints/")
    vecnormalize_path = os.path.join(CALLBACKS_DIR, "vecnormalize_stats/")
    replay_buffer_path = os.path.join(CALLBACKS_DIR, "replay_buffers/")
    
    # CustomCheckpointCallback sẽ lưu model và replay buffer
    checkpoint_callback = CustomCheckpointCallback(
        save_freq=save_freq_n_calls,
        name_prefix=f"{args.algo}_sumo",
        checkpoint_path=checkpoint_path,
        vecnormalize_path=vecnormalize_path,
        replay_buffer_path=replay_buffer_path,
        save_path=checkpoint_path,  # Tham số bắt buộc cho class cha
        verbose=1
    )
    
    # VecNormalizeSaveCallback sẽ lưu normalization stats
    vecnormalize_callback = VecNormalizeSaveCallback(
        save_freq=save_freq_n_calls,
        name_prefix=f"{args.algo}_sumo",
        vecnormalize_path=vecnormalize_path,
        verbose=1
    )
    
    tensorboard_callback = TensorboardCallback(log_freq=5000, verbose=0)
    
    callback = CallbackList([checkpoint_callback, vecnormalize_callback, tensorboard_callback])

    print("\n🚀 Starting model learning...")
    print(f"📊 Total timesteps: {args.steps:,}")
    print(f"💾 Save frequency: every {args.save_freq_timesteps} steps")
    print(f"🖥️ Device: {args.device}")
    print("----------------------------------\n")
    
    try:
        model.learn(
            total_timesteps=args.steps,
            callback=callback,
            progress_bar=True,
            reset_num_timesteps=False,
            log_interval=10
        )
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n🧹 Cleaning up...")
        env.close()

    print("\n✅ TRAINING COMPLETED!")


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    train()