import os
import argparse
import multiprocessing
from pathlib import Path
import time

# Import thư viện RL
import gymnasium as gym
from stable_baselines3 import PPO, DQN, A2C
from stable_baselines3.common.vec_env import  DummyVecEnv, SubprocVecEnv,VecFrameStack
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecNormalize # -> ?
import json
from typing import Callable
# Import các file .py của bạn
from utils.env import SumoEnv  
from utils.checkpointcallback import CustomCheckpointCallback

# ==============================
# 1. Parse arguments
# ==============================
parser = argparse.ArgumentParser()
parser.add_argument("--algo", type=str, default="A2C", help="RL thuật toán: PPO / DQN / A2C")
parser.add_argument("--log_name", type=str, default="A2C", help="Tên folder log")
parser.add_argument("--steps", type=int, default=100000)
parser.add_argument("--device", type=str, default="cuda")
parser.add_argument("--save_freq_timesteps", type=int, default=1000)
parser.add_argument("--seed", type=int, default=30500)
parser.add_argument("--gui", action="store_true", help="True để bật GUI SUMO khi train")
parser.add_argument("--NUM_ENVS", type=int, default=1, help="Số môi trường chạy song song")
parser.add_argument("--clustering", action="store_true", help="True chia sample từ dể đến khó")
parser.add_argument("--log_each_step", action="store_true", help="True chia sample từ dể đến khó")
parser.add_argument("--is_test", type=bool, default=False, help="True để chạy ở chế độ test")
parser.add_argument("--weight_for_scenes", type=json.loads, default=[0.3, 0.3, 0.3], help="True để chạy ở chế độ test")
parser.add_argument("--period_start_at", type=int, default=0, help="True để chạy ở chế độ test")
parser.add_argument("--no-random-clustering", dest="random_in_clustering", action="store_false", help="Tắt random")
parser.add_argument("--enable_dashboard", action="store_true", help="Tắt random")
parser.set_defaults(random_in_clustering=True)
args = parser.parse_args()

# ==============================
# 2. SUMO config & Paths
# ==============================
# FIX: Chuyển sang đường dẫn tuyệt đối hoặc tương đối từ thư mục hiện tại
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Cách 1: Nếu bạn có file env.sumocfg trong thư mục ultils/environments/balance_env/
SUMOCFG_PATH = os.path.join(BASE_DIR, "utils", "environments", "edited_env", "env.sumocfg")

# Cách 2: Hoặc nếu bạn muốn dùng đường dẫn khác, sửa ở đây
# SUMOCFG_PATH = r"D:\Path\To\Your\env.sumocfg"

TLS_ID = "J25"
LOG_DIR = f"logs/{args.log_name}/"
CALLBACKS_DIR = os.path.join(LOG_DIR, "callbacks/")

print(f"📍 Project directory: {BASE_DIR}")
print(f"📍 SUMO config path: {SUMOCFG_PATH}")

# Kiểm tra file tồn tại trước khi chạy
if not os.path.exists(SUMOCFG_PATH):
    print(f"\n❌ ERROR: SUMO config file không tồn tại!")
    print(f"   Path: {SUMOCFG_PATH}")
    print(f"\n💡 Giải pháp:")
    print(f"   1. Kiểm tra đường dẫn trong train.py")
    print(f"   2. Hoặc sửa SUMOCFG_PATH thành đường dẫn đầy đủ của file .sumocfg")
    exit(1)

def linear_schedule(initial_value: float) -> Callable[[float], float]:
    """
    Learning rate schedule:
    - initial_value: Learning rate ban đầu (lúc mới train)
    - progress_remaining: Giá trị từ 1.0 xuống 0.0 do SB3 tự cung cấp trong quá trình train.
    """
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return func

# ==============================
# 3. ENV MAKER CLASS (Windows-compatible)
# ==============================
class EnvMaker:
    """
    Class wrapper để tránh lỗi pickling trên Windows
    """
    def __init__(self, rank, seed, sumocfg_path, tls_id, gui, num_envs, log_dir):
        self.rank = rank
        self.seed = seed
        self.sumocfg_path = sumocfg_path
        self.tls_id = tls_id
        self.gui = gui
        self.num_envs = num_envs
        self.log_dir = log_dir
    
    def __call__(self):
        """Được gọi khi tạo môi trường"""
        # Delay để tránh port collision
        time.sleep(self.rank * 0.3)
        
        # Tính port_seed
        port_seed = self.rank + self.seed * self.num_envs
        
        # Tạo thư mục log riêng
        monitor_log_dir = os.path.join(self.log_dir, f"monitor/monitor_{port_seed}")
        os.makedirs(monitor_log_dir, exist_ok=True)
        # Tạo môi trường
        env = SumoEnv(
            sumocfg_path=self.sumocfg_path,
            tls_id=self.tls_id,
            gui=self.gui,
            port_seed=port_seed,
            clustering = args.clustering,
            log_each_step = args.log_each_step,
            is_test = args.is_test,
            period_start_at = args.period_start_at,
            random = args.random_in_clustering,
            weight_for_scenes = args.weight_for_scenes
           
        )
        
        # Wrap với Monitor
        env = Monitor(env, monitor_log_dir)
        return env

# ==============================
# 4. Main training
# ==============================
def train():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CALLBACKS_DIR, exist_ok=True)

    print(f"\n🚦 Training {args.algo} ...")
    print("----------------------------------")

    # --- Tạo vectorized env (Windows-compatible) ---
    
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
    
    # Dùng DummyVecEnv cho 1 env, SubprocVecEnv cho nhiều envs
    if args.NUM_ENVS == 1:
        print("ℹ️  Using DummyVecEnv (single environment)")
        env = DummyVecEnv(env_fns)
    else:

        print(f"ℹ️  Using SubprocVecEnv ({args.NUM_ENVS} parallel environments)")
        env = SubprocVecEnv(env_fns)

    # Load VecNormalize nếu có
    vecnormalize_dir = Path(CALLBACKS_DIR) / "vecnormalize_stats"
    last_vecnormalize = None
    if vecnormalize_dir.exists():
        vecnormalize = list(vecnormalize_dir.glob(f"{args.algo}_sumo_vecnormalize_*.pkl"))
        if vecnormalize:
            def extract_step(path):
                try:
                    return int(path.stem.split('_')[-2])
                except:
                    return 0
            last_vecnormalize = max(vecnormalize, key=extract_step)


    if last_vecnormalize:
        env = VecNormalize.load(last_vecnormalize, env)
        env.training = True
        env.norm_reward = True
        print(f"✅ Vecnormalize loaded: {last_vecnormalize.name}")
    else:
        print("🆕 No VecNormalize stats found → creating new")
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_reward=10.0)


    env = VecFrameStack(env, n_stack=3)


    # --- Chọn model RL ---
    algo_dict = {"PPO": PPO, "DQN": DQN, "A2C": A2C}
    if args.algo not in algo_dict:
        raise ValueError(f"❌ Thuật toán '{args.algo}' không hỗ trợ.")
    
    algo_class = algo_dict[args.algo]

    # --- Logic tìm checkpoint model ---
    checkpoint_dir = Path(CALLBACKS_DIR) / "checkpoints"
    last_checkpoint = None
    if checkpoint_dir.exists():
        checkpoints = list(checkpoint_dir.glob(f"{args.algo}_sumo_*.zip"))
        if checkpoints:
            def extract_step(path):
                try:
                    return int(path.stem.split('_')[-2])
                except:
                    return 0
            last_checkpoint = max(checkpoints, key=extract_step)


    initial_lr = 7e-4

    if last_checkpoint:
        print(f"\n🔍 Found checkpoint: {last_checkpoint.name}")
        print("➡️  Loading model to continue training...")
        
        # Khi load, ta ghi đè learning_rate bằng schedule mới
        model = algo_class.load(
            last_checkpoint,
            env=env,
            # custom_objects giúp đảm bảo LR schedule được ghi đè lên optimizer cũ
            custom_objects={
                "learning_rate": linear_schedule(initial_lr),
                "lr_schedule": linear_schedule(initial_lr),
                "clip_range": lambda _: 0.2 # Reset clip range nếu cần
            },
            device=args.device,
            tensorboard_log=os.path.join(LOG_DIR, "tensorboard/"),
            # Một số version SB3 mới cho phép truyền thẳng learning_rate vào load:
            learning_rate=linear_schedule(initial_lr) 
        )
        print(f"✅ Model loaded from {last_checkpoint.name}")
    else:
        print("\n🆕 No checkpoint found → training new model")
        model = algo_class(
            "MlpPolicy",
            env,
            tensorboard_log=os.path.join(LOG_DIR, "tensorboard/"),
            learning_rate=linear_schedule(initial_lr), # <--- Áp dụng ở đây cho model mới
            device=args.device,
            verbose=0,
            seed=args.seed,
        )

    # --- Tải replay buffer (chỉ cho DQN) ---
    if args.algo == "DQN":
        replay_dir = Path(CALLBACKS_DIR) / "replay_buffers"
        if replay_dir.exists():
            replay_files = sorted(replay_dir.glob(f"{args.algo}_sumo_*.pkl"))
            if replay_files:
                last_replay = replay_files[-1]
                print(f"♻️ Replay buffer found: {last_replay.name}")
                try:
                    model.load_replay_buffer(last_replay)
                    print("✅ Replay buffer loaded successfully")
                except Exception as e:
                    print(f"⚠️ Could not load replay buffer: {e}")
    else:
        if args.algo in ["PPO", "A2C"]:
            print(f"ℹ️ {args.algo} không sử dụng replay buffer (on-policy algorithm)")

    # --- Tạo callback để lưu checkpoint ---
    save_freq_n_calls = max(1, args.save_freq_timesteps // args.NUM_ENVS)

    checkpoint_path = os.path.join(CALLBACKS_DIR, "checkpoints/")
    vecnormalize_path = os.path.join(CALLBACKS_DIR, "vecnormalize_stats/")
    replay_buffer_path = os.path.join(CALLBACKS_DIR, "replay_buffers/")
    
    os.makedirs(checkpoint_path, exist_ok=True)
    os.makedirs(vecnormalize_path, exist_ok=True)
    os.makedirs(replay_buffer_path, exist_ok=True)
        
    checkpoint_callback = CustomCheckpointCallback(
        save_freq=save_freq_n_calls,
        name_prefix=f"{args.algo}_sumo",
        checkpoint_path=checkpoint_path,
        vecnormalize_path=vecnormalize_path,
        replay_buffer_path=replay_buffer_path,
    )


    # --- Train ---
    print("\n🚀 Starting model learning...")
    print(f"📊 Total timesteps: {args.steps:,}")
    print(f"💾 Save frequency: every {args.save_freq_timesteps} steps")
    print(f"🖥️ Device: {args.device}")
    print("----------------------------------\n")
    
    try:
        model.learn(
            total_timesteps=args.steps,
            callback=checkpoint_callback,
            progress_bar=True,
            reset_num_timesteps=False,
            log_interval=1
        )
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training error: {e}")
        raise
    finally:
        env.close()

    print("\n✅ TRAINING COMPLETED!")
    print("----------------------------------")

if __name__ == "__main__":
    # Tắt thanh progress của tqdm trong subprocess
    os.environ["TQDM_DISABLE"] = "1"
    
    # CRITICAL: Set start method TRƯỚC KHI import bất kỳ thứ gì
    multiprocessing.set_start_method("spawn", force=True)
    
    train()