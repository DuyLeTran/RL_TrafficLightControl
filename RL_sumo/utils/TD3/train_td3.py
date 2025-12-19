# =====================================================================
# train_td3.py — BẢN HOÀN HẢO, ĐỒNG BỘ VỚI SUMO_ENV & REWARD MỚI
# =====================================================================

import os
import numpy as np

from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback

from utils.sumo_env_td3 import SumoTrafficEnvTD3


# =====================================================================
# PROGRESS CALLBACK — BẢN FIX HOÀN CHỈNH
# =====================================================================

class ProgressCallback(BaseCallback):
    """
    Theo dõi tiến độ + log ra file.
    """

    def __init__(
        self,
        total_timesteps: int,
        check_freq: int = 10_000,
        log_interval: int = 100,
        log_path: str | None = None,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.check_freq = check_freq
        self.log_interval = log_interval
        self.log_path = log_path

        self.log_file = None
        self.ep_rewards = []
        self.ep_durations = []
        self.current_ep_reward = 0.0

    # --------------------------------------------------------------
    def _on_training_start(self):
        if self.log_path:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            self.log_file = open(self.log_path, "a", encoding="utf-8")
            self.log_file.write("\n======= BẮT ĐẦU TRAIN TD3 =======\n")
            self.log_file.flush()

        print("\n🚦 BẮT ĐẦU TRAIN TD3 — SUMO J2\n")

    # --------------------------------------------------------------
    def log(self, text: str):
        if self.log_file:
            self.log_file.write(text + "\n")
            self.log_file.flush()

    # --------------------------------------------------------------
    def _on_step(self):
        # reward
        r = float(self.locals["rewards"][0])
        self.current_ep_reward += r

        # info
        infos = self.locals.get("infos", [{}])
        info = infos[0] if isinstance(infos, list) else infos

        # check if done
        done = bool(self.locals["dones"][0])

        # 1) Log theo step
        if self.num_timesteps % self.log_interval == 0:
            self.log(
                f"[STEP {self.num_timesteps}] "
                f"reward={r:.3f}, ep_reward={self.current_ep_reward:.3f}"
            )

        # 2) Khi episode kết thúc
        if done:
            sim_time = float(info.get("sim_time", -1.0))
            self.ep_rewards.append(self.current_ep_reward)
            self.ep_durations.append(sim_time)
            self.log(
                f"[EP {len(self.ep_rewards)} END] sim_time={sim_time:.1f}s, total_reward={self.current_ep_reward:.3f}"
            )
            print(
                f"🟩 EPISODE END | sim_time={sim_time:.1f}s | reward={self.current_ep_reward:.3f}"
            )
            self.current_ep_reward = 0.0  # reset

        # 3) In tiến độ
        if self.num_timesteps % self.check_freq == 0:
            pct = 100.0 * self.num_timesteps / self.total_timesteps
            last = self.ep_rewards[-1] if self.ep_rewards else np.nan
            avg10 = np.mean(self.ep_rewards[-10:]) if len(self.ep_rewards) >= 10 else np.nan

            print("====================================================")
            print(f"📈 TIẾN ĐỘ: {pct:.1f}% ({self.num_timesteps}/{self.total_timesteps})")
            print(f"   ➤ Last reward: {last:.3f}")
            print(f"   ➤ Mean last 10 ep: {avg10:.3f}")
            print("====================================================")

        return True

    # --------------------------------------------------------------
    def _on_training_end(self):
        print("\n✅ TRAIN HOÀN TẤT — LƯU LOG & ĐÓNG FILE\n")
        if self.log_file:
            self.log_file.write("======= KẾT THÚC TRAIN TD3 =======\n")
            self.log_file.close()
            self.log_file = None


# =====================================================================
# AUTOSAVE CALLBACK — BẢN FIX AN TOÀN
# =====================================================================

class AutoSaveCallback(BaseCallback):
    def __init__(self, save_dir: str, save_freq: int = 10_000, base="td3_j2_step", verbose: int = 1):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.save_freq = save_freq
        self.base = base

    def _on_step(self):
        if self.num_timesteps and self.num_timesteps % self.save_freq == 0:
            os.makedirs(self.save_dir, exist_ok=True)
            path = os.path.join(self.save_dir, f"{self.base}_{self.num_timesteps}.zip")
            self.model.save(path)
            print(f"💾 AutoSaved → {path}")
        return True


# =====================================================================
# TRAIN TD3
# =====================================================================

def main():
    SAVE_DIR = r"F:\new_network\new_road\model"
    os.makedirs(SAVE_DIR, exist_ok=True)

    LOG_FILE = os.path.join(SAVE_DIR, "train_log.txt")
    TB_DIR = os.path.join(SAVE_DIR, "tb_logs")

    env = SumoTrafficEnvTD3()

    # Noise
    n_actions = env.action_space.shape[-1]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=0.2 * np.ones(n_actions),   # explore mạnh hơn chút
    )

    # Model
    model = TD3(
        "MlpPolicy",
        env,
        action_noise=action_noise,
        buffer_size=100_000,
        learning_rate=1e-3,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        train_freq=(1, "step"),
        gradient_steps=1,
        verbose=1,
        tensorboard_log=TB_DIR,
        device="cuda",
        seed=42,
    )

    TOTAL_STEPS = 200_000

    callbacks = [
        ProgressCallback(
            total_timesteps=TOTAL_STEPS,
            check_freq=10_000,
            log_interval=200,
            log_path=LOG_FILE,
            verbose=1,
        ),
        AutoSaveCallback(
            save_dir=SAVE_DIR,
            save_freq=10_000,
            base="td3_sumo_j2_step",
        ),
    ]

    try:
        model.learn(
            total_timesteps=TOTAL_STEPS,
            tb_log_name="td3_run_j2",
            callback=callbacks,
        )
    finally:
        final_path = os.path.join(SAVE_DIR, "td3_sumo_j2_final_latest.zip")
        model.save(final_path)
        print(f"\n💾 Saved FINAL model → {final_path}")
        env.close()


# =====================================================================
if __name__ == "__main__":
    main()
