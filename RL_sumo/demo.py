import tkinter as tk
from tkinter import ttk
import os
import sys
import traci
import numpy as np
from pathlib import Path
from stable_baselines3 import PPO, A2C, DQN, TD3, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize, VecFrameStack
import time

# Import both environment classes
from utils.env import SumoEnv  # Môi trường cũ (3 phases)
from utils.sumo_env_td3 import SumoTrafficEnvTD3  # Môi trường mới (2 phases)

# Import freeze wrapper
import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnvWrapper

class FreezeWrapper(gym.Wrapper):
    """
    Wrapper để freeze environment khi done, không auto-reset.
    Giữ observation và info cuối cùng, trả về done=False để tránh SubprocVecEnv reset.
    """
    def __init__(self, env):
        super().__init__(env)
        self.is_frozen = False
        self.frozen_obs = None
        self.frozen_info = None
        
    def reset(self, **kwargs):
        """Reset bình thường"""
        self.is_frozen = False
        self.frozen_obs = None
        self.frozen_info = None
        return self.env.reset(**kwargs)
    
    def step(self, action):
        """
        Step environment, nhưng freeze khi done thay vì để SubprocVecEnv reset
        """
        if self.is_frozen:
            # Đã frozen - trả về obs cũ, reward=0, done=False
            return self.frozen_obs, 0.0, False, False, self.frozen_info
        
        # Chạy step bình thường
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        
        if done:
            # Freeze ngay khi done
            self.is_frozen = True
            self.frozen_obs = obs
            self.frozen_info = info
            self.frozen_info['_frozen'] = True
            # Trả về done=False để SubprocVecEnv KHÔNG reset
            return obs, reward, False, False, info
        
        return obs, reward, terminated, truncated, info


class FreezeVecEnvWrapper(VecEnvWrapper):
    """
    VecEnv wrapper để track frozen states
    """
    def __init__(self, venv):
        super().__init__(venv)
        self.frozen_mask = np.zeros(self.num_envs, dtype=bool)
    
    def reset(self):
        self.frozen_mask[:] = False
        return self.venv.reset()
    
    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        
        # Check frozen status từ info
        for i, info in enumerate(infos):
            if info.get('_frozen', False):
                self.frozen_mask[i] = True
        
        return obs, rewards, dones, infos
    
    def is_all_frozen(self):
        """Check nếu tất cả environments đã frozen"""
        return np.all(self.frozen_mask)

# --- CẤU HÌNH ---
# Cấu hình cho TD3 (2-phase environment)
TD3_CONFIG = {
    "sumocfg": r".\utils\environments\2_direction_intersection\1.sumocfg",
    "tls_id": "J3",
    "env_class": SumoTrafficEnvTD3,
    "frame_stack": 1,  # TD3 thường không cần frame stack
    "algo_class": TD3
}

# Cấu hình cho A2C/PPO/DQN (3-phase environment cũ)
CLASSIC_CONFIG = {
    "sumocfg": r".\utils\environments\edited_env\env.sumocfg",
    "tls_id": "J25",
    "env_class": SumoEnv,
    "frame_stack": 3,
    "algo_classes": {"PPO": PPO, "A2C": A2C, "DQN": DQN}
}

LOG_DIR = "logs"

# --- GLOBAL FACTORY FUNCTIONS (for SubprocVecEnv pickling) ---
# Biến global để lưu config hiện tại
CURRENT_CONFIG = None
CURRENT_ALGO = None

def make_baseline_env_global():
    """Global factory for baseline - picklable"""
    if CURRENT_CONFIG is None:
        raise RuntimeError("CURRENT_CONFIG not set!")
    
    env_class = CURRENT_CONFIG["env_class"]
    
    if env_class == SumoTrafficEnvTD3:
        # TD3 environment
        env = SumoTrafficEnvTD3(
            sumocfg_path=CURRENT_CONFIG["sumocfg"],
            tls_id=CURRENT_CONFIG["tls_id"],
            gui=True,
            is_test=True,
            base_line_test=True,
            port_seed=8000,
            algo_name="TD3",
            is_evaluate=True,
            log_each_step=False
        )
    else:
        # Classic environment (SumoEnv)
        env = SumoEnv(
            sumocfg_path=CURRENT_CONFIG["sumocfg"],
            tls_id=CURRENT_CONFIG["tls_id"],
            gui=True,
            is_test=True,
            base_line_test=True,
            port_seed=8000,
            algo_name="A2C",
            is_evaluate=True,
            log_each_step=False
        )
    
    env = FreezeWrapper(env)
    return env

def make_ai_env_global():
    """Global factory for AI - picklable"""
    if CURRENT_CONFIG is None or CURRENT_ALGO is None:
        raise RuntimeError("CURRENT_CONFIG or CURRENT_ALGO not set!")
    
    env_class = CURRENT_CONFIG["env_class"]
    
    if env_class == SumoTrafficEnvTD3:
        # TD3 environment
        env = SumoTrafficEnvTD3(
            sumocfg_path=CURRENT_CONFIG["sumocfg"],
            tls_id=CURRENT_CONFIG["tls_id"],
            gui=True,
            is_test=True,
            base_line_test=False,
            port_seed=9000,
            algo_name=CURRENT_ALGO,
            is_evaluate=True,
            log_each_step=False
        )
    else:
        # Classic environment (SumoEnv)
        env = SumoEnv(
            sumocfg_path=CURRENT_CONFIG["sumocfg"],
            tls_id=CURRENT_CONFIG["tls_id"],
            gui=True,
            is_test=True,
            base_line_test=False,
            port_seed=9000,
            algo_name=CURRENT_ALGO,
            is_evaluate=True,
            log_each_step=False
        )
    
    env = FreezeWrapper(env)
    return env

class FlexibleSumoDashboard:
    def __init__(self, root):
        self.root = root
        
        # Default: TD3 mode
        self.env_mode = "TD3"  # "TD3" hoặc "CLASSIC"
        self.algo_name = "TD3"
        
        self.root.title(f"Dual GUI Comparison: Baseline vs AI ({self.algo_name})")
        
        # Tracking environments
        self.parallel_env = None
        
        # 📊 Stored results for comparison
        self.baseline_results = {
            'finish_time': None,
            'max_total_wait': 0.0,
            'max_wait': 0.0,
            'max_halt': 0,
            'completed': False
        }
        
        self.ai_results = {
            'finish_time': None,
            'max_total_wait': 0.0,
            'max_wait': 0.0,
            'max_halt': 0,
            'completed': False
        }
        
        # Current tracking
        self.current_base_time = 0
        self.current_ai_time = 0
        
        # Runtime tracking
        self.current_base_total_wait = 0.0
        self.current_base_max_wait = 0.0
        self.current_base_halt = 0
        
        self.current_ai_total_wait = 0.0
        self.current_ai_max_wait = 0.0
        self.current_ai_halt = 0
        
        self.is_running = False
        
        # --- LAYOUT ---
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        
        dash_w = 600
        dash_h = 750
        dash_x = (screen_width - dash_w) // 2
        dash_y = screen_height - dash_h - 50

        self.root.geometry(f"{dash_w}x{dash_h}+{dash_x}+{dash_y}")
        
        # --- LOAD MODEL ---
        self.model = None
        self.vec_stats_path = None
        
        # --- UI ---
        self.create_ui()
        
        # Load initial model
        self._update_config_and_load_model()

    def create_ui(self):
        lbl_title = tk.Label(self.root, text=f"AI Traffic Control - Dual GUI Comparison", 
                            font=("Arial", 14, "bold"))
        lbl_title.pack(pady=10)
        
        # ==================== ENVIRONMENT MODE SELECTION ====================
        frame_env_mode = tk.LabelFrame(self.root, text="🌍 Select Environment Type", 
                                       font=("Arial", 10, "bold"))
        frame_env_mode.pack(fill="x", padx=10, pady=5)
        
        self.env_mode_var = tk.StringVar(value="TD3")
        
        env_frame_inner = tk.Frame(frame_env_mode)
        env_frame_inner.pack(pady=5)
        
        tk.Radiobutton(
            env_frame_inner, 
            text="TD3 (2-Phase)", 
            variable=self.env_mode_var, 
            value="TD3",
            font=("Arial", 10),
            command=self.on_env_mode_change
        ).pack(side="left", padx=15)
        
        tk.Radiobutton(
            env_frame_inner, 
            text="Classic (3-Phase: A2C/PPO/DQN)", 
            variable=self.env_mode_var, 
            value="CLASSIC",
            font=("Arial", 10),
            command=self.on_env_mode_change
        ).pack(side="left", padx=15)
        
        # ==================== ALGORITHM SELECTION ====================
        frame_algo = tk.LabelFrame(self.root, text="🤖 Select AI Algorithm", 
                                   font=("Arial", 10, "bold"))
        frame_algo.pack(fill="x", padx=10, pady=5)
        
        self.algo_var = tk.StringVar(value="TD3")
        
        self.algo_frame_inner = tk.Frame(frame_algo)
        self.algo_frame_inner.pack(pady=5)
        
        # Tạo radio buttons (sẽ được update trong on_env_mode_change)
        self._update_algo_radio_buttons()
        
        # ==================== MODE SELECTION ====================
        frame_mode = tk.LabelFrame(self.root, text="🎯 Select Simulation Mode", 
                                   font=("Arial", 10, "bold"))
        frame_mode.pack(fill="x", padx=10, pady=5)
        
        self.mode_var = tk.StringVar(value="both")
        
        tk.Radiobutton(frame_mode, text="⚡ Run Both (Parallel - Dual GUI)", 
                      variable=self.mode_var, value="both", 
                      font=("Arial", 10), command=self.on_mode_change).pack(anchor="w", padx=20, pady=2)
        tk.Radiobutton(frame_mode, text="🛑 Run Baseline Only", 
                      variable=self.mode_var, value="baseline",
                      font=("Arial", 10), command=self.on_mode_change).pack(anchor="w", padx=20, pady=2)
        tk.Radiobutton(frame_mode, text="🤖 Run AI Only", 
                      variable=self.mode_var, value="ai",
                      font=("Arial", 10), command=self.on_mode_change).pack(anchor="w", padx=20, pady=2)
        
        # ==================== INFO PANEL ====================
        self.frame_info = tk.LabelFrame(self.root, text="ℹ️ Mode Info", 
                                       font=("Arial", 10, "bold"))
        self.frame_info.pack(fill="x", padx=10, pady=5)
        
        self.info_text_label = tk.Label(
            self.frame_info,
            text="🖥️ Cả 2 GUI hiển thị đồng thời (Baseline & AI)\n"
                 "⚡ Chạy song song mượt mà với SubprocVecEnv\n"
                 "⏳ Đợi CẢ 2 hoàn thành mới dừng\n"
                 "💾 Lưu lịch sử để so sánh",
            font=("Arial", 8),
            fg="blue",
            justify="left"
        )
        self.info_text_label.pack(padx=10, pady=5)
        
        # ==================== COMPARISON DISPLAY ====================
        frame_compare = tk.Frame(self.root)
        frame_compare.pack(fill="both", expand=True, padx=5)
        
        # -------------------- BASELINE (LEFT) --------------------
        frame_base = tk.LabelFrame(frame_compare, text="🛑 BASELINE (Fixed)", 
                                   fg="red", font=("Arial", 10, "bold"))
        frame_base.pack(side="left", fill="both", expand=True, padx=2)
        
        self.lbl_base_sim_time = tk.Label(frame_base, text="Sim Time: --", 
                                          font=("Arial", 10, "bold"), fg="gray")
        self.lbl_base_sim_time.pack(pady=3)
        
        self.lbl_base_total_wait = tk.Label(frame_base, text="Total Wait: --", 
                                            font=("Arial", 10), fg="gray")
        self.lbl_base_total_wait.pack(pady=3)
        
        self.lbl_base_max_wait = tk.Label(frame_base, text="Max Wait: --", 
                                          font=("Arial", 10), fg="gray")
        self.lbl_base_max_wait.pack(pady=3)
        
        self.lbl_base_halt = tk.Label(frame_base, text="Halting: --", 
                                      font=("Arial", 10), fg="gray")
        self.lbl_base_halt.pack(pady=3)
        
        self.lbl_base_phase = tk.Label(frame_base, text="Phase: -", 
                                       font=("Courier", 9), fg="gray")
        self.lbl_base_phase.pack(pady=3)
        
        self.lbl_base_status = tk.Label(frame_base, text="Not Run", 
                                        font=("Arial", 9, "bold"), fg="gray")
        self.lbl_base_status.pack(pady=5)

        # -------------------- AI (RIGHT) --------------------
        frame_ai = tk.LabelFrame(frame_compare, text=f"🤖 AI AGENT ({self.algo_name})", 
                                fg="blue", font=("Arial", 10, "bold"))
        frame_ai.pack(side="right", fill="both", expand=True, padx=2)
        
        self.frame_ai = frame_ai
        
        self.lbl_ai_sim_time = tk.Label(frame_ai, text="Sim Time: --", 
                                        font=("Arial", 10, "bold"), fg="gray")
        self.lbl_ai_sim_time.pack(pady=3)
        
        self.lbl_ai_total_wait = tk.Label(frame_ai, text="Total Wait: --", 
                                          font=("Arial", 10), fg="gray")
        self.lbl_ai_total_wait.pack(pady=3)
        
        self.lbl_ai_max_wait = tk.Label(frame_ai, text="Max Wait: --", 
                                        font=("Arial", 10), fg="gray")
        self.lbl_ai_max_wait.pack(pady=3)
        
        self.lbl_ai_halt = tk.Label(frame_ai, text="Halting: --", 
                                    font=("Arial", 10), fg="gray")
        self.lbl_ai_halt.pack(pady=3)
        
        self.lbl_ai_phase = tk.Label(frame_ai, text="Phase: -", 
                                     font=("Courier", 9), fg="gray")
        self.lbl_ai_phase.pack(pady=3)
        
        self.lbl_ai_status = tk.Label(frame_ai, text="Not Run", 
                                      font=("Arial", 9, "bold"), fg="gray")
        self.lbl_ai_status.pack(pady=5)
        
        # ==================== WINNER ====================
        self.lbl_winner = tk.Label(self.root, text="", font=("Arial", 12, "bold"))
        self.lbl_winner.pack(pady=8)
        
        # ==================== CONTROLS ====================
        frame_ctrl = tk.Frame(self.root)
        frame_ctrl.pack(fill="x", padx=10, pady=10)
        
        self.btn_start = tk.Button(frame_ctrl, text="▶ START DUAL SIMULATION", 
                                   command=self.start_simulation, 
                                   bg="#5cb85c", fg="white", 
                                   font=("Arial", 11, "bold"), height=2)
        self.btn_start.pack(fill="x", pady=2)
        
        self.btn_stop = tk.Button(frame_ctrl, text="⏹ STOP", 
                                 command=self.stop_simulation, 
                                 bg="#d9534f", fg="white", state="disabled")
        self.btn_stop.pack(fill="x", pady=2)
        
        self.btn_reset = tk.Button(frame_ctrl, text="🔄 RESET ALL DATA", 
                                   command=self.reset_all_data,
                                   bg="#f0ad4e", fg="white")
        self.btn_reset.pack(fill="x", pady=2)

        # ==================== STATUS ====================
        self.lbl_status = tk.Label(self.root, text="Ready", bd=1, 
                                   relief=tk.SUNKEN, anchor=tk.W)
        self.lbl_status.pack(side=tk.BOTTOM, fill=tk.X)

    def _update_algo_radio_buttons(self):
        """Update radio buttons dựa trên env_mode"""
        # Clear old buttons
        for widget in self.algo_frame_inner.winfo_children():
            widget.destroy()
        
        if self.env_mode == "TD3":
            # Chỉ có TD3
            tk.Radiobutton(
                self.algo_frame_inner, 
                text="TD3", 
                variable=self.algo_var, 
                value="TD3",
                font=("Arial", 10),
                command=self.on_algo_change
            ).pack(side="left", padx=15)
        else:
            # Classic algorithms
            for algo in ["PPO", "A2C", "DQN"]:
                tk.Radiobutton(
                    self.algo_frame_inner, 
                    text=algo, 
                    variable=self.algo_var, 
                    value=algo,
                    font=("Arial", 10),
                    command=self.on_algo_change
                ).pack(side="left", padx=15)

    def on_env_mode_change(self):
        """Callback khi thay đổi environment mode"""
        if self.is_running:
            self.lbl_status.config(text="⚠️ Stop simulation first to change environment!")
            self.env_mode_var.set(self.env_mode)
            return
        
        new_mode = self.env_mode_var.get()
        self.env_mode = new_mode
        
        # Update algo selection
        if new_mode == "TD3":
            self.algo_var.set("TD3")
            self.algo_name = "TD3"
        else:
            self.algo_var.set("A2C")
            self.algo_name = "A2C"
        
        # Update radio buttons
        self._update_algo_radio_buttons()
        
        # Load model
        self._update_config_and_load_model()
        
        # Update UI
        self.root.title(f"Dual GUI Comparison: Baseline vs AI ({self.algo_name})")
        self.frame_ai.config(text=f"🤖 AI AGENT ({self.algo_name})")
        self.lbl_status.config(text=f"✅ Switched to {new_mode} mode - {self.algo_name}")

    def on_algo_change(self):
        """Callback khi thay đổi algorithm"""
        new_algo = self.algo_var.get()
        
        if self.is_running:
            self.lbl_status.config(text="⚠️ Stop simulation first to change algorithm!")
            self.algo_var.set(self.algo_name)
            return
        
        old_algo = self.algo_name
        self.algo_name = new_algo
        
        self._update_config_and_load_model()
        
        if not self.model:
            self.lbl_status.config(text=f"❌ Model {self.algo_name} not found!")
            self.algo_name = old_algo
            self.algo_var.set(old_algo)
            self._update_config_and_load_model()
        else:
            self.root.title(f"Dual GUI Comparison: Baseline vs AI ({self.algo_name})")
            self.frame_ai.config(text=f"🤖 AI AGENT ({self.algo_name})")
            self.lbl_status.config(text=f"✅ Switched to {self.algo_name}")
            
            print(f"🔄 Switched to {self.algo_name}")

    def _update_config_and_load_model(self):
        """Update global config và load model"""
        global CURRENT_CONFIG, CURRENT_ALGO
        
        if self.env_mode == "TD3":
            CURRENT_CONFIG = TD3_CONFIG
        else:
            CURRENT_CONFIG = CLASSIC_CONFIG
        
        CURRENT_ALGO = self.algo_name
        
        # Load model
        self.model, self.vec_stats_path = self.load_model_and_stats(self.algo_name)

    def on_mode_change(self):
        """Callback khi thay đổi mode"""
        mode = self.mode_var.get()
        
        if mode == "both":
            info_text = ("🖥️ Cả 2 GUI hiển thị đồng thời (Baseline & AI)\n"
                        "⚡ Chạy song song mượt mà với SubprocVecEnv\n"
                        "⏳ Đợi CẢ 2 hoàn thành mới dừng\n"
                        "💾 Lưu lịch sử để so sánh")
        elif mode == "baseline":
            info_text = ("🛑 Chỉ chạy Baseline với GUI\n"
                        "💾 Kết quả được lưu lại để so sánh\n"
                        "📊 Có thể so với AI đã chạy trước đó")
        else:  # ai
            info_text = (f"🤖 Chỉ chạy AI ({self.algo_name}) với GUI\n"
                        "💾 Kết quả được lưu lại để so sánh\n"
                        "📊 Có thể so với Baseline đã chạy trước đó")
        
        self.info_text_label.config(text=info_text)

    def load_model_and_stats(self, algo):
        """Load model và stats"""
        log_path = Path(LOG_DIR) / algo / "callbacks"
        
        checkpoints = log_path / "checkpoints"
        if not checkpoints.exists():
            print(f"⚠️ Checkpoint folder not found: {checkpoints}")
            return None, None
            
        zips = list(checkpoints.glob("*.zip"))
        if not zips:
            print(f"⚠️ No model files found in {checkpoints}")
            return None, None
            
        model_path = max(zips, key=lambda f: f.stat().st_mtime)
        
        vec_path = log_path / "vecnormalize_stats"
        vec_file = None
        if vec_path.exists():
            v_files = list(vec_path.glob(f"{algo}_sumo_*.pkl"))
            if v_files:
                vec_file = max(v_files, key=lambda f: f.stat().st_mtime)
        
        print(f"✅ Loaded Model: {model_path.name}")
        if vec_file:
            print(f"✅ Loaded Stats: {vec_file.name}")
        
        # Load model based on algo
        try:
            if self.env_mode == "TD3":
                model = TD3.load(model_path)
            else:
                algo_map = {"PPO": PPO, "A2C": A2C, "DQN": DQN}
                model = algo_map[algo].load(model_path)
            return model, vec_file
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return None, None

    def reset_all_data(self):
        """Reset tất cả dữ liệu đã lưu"""
        self.baseline_results = {
            'finish_time': None,
            'max_total_wait': 0.0,
            'max_wait': 0.0,
            'max_halt': 0,
            'completed': False
        }
        
        self.ai_results = {
            'finish_time': None,
            'max_total_wait': 0.0,
            'max_wait': 0.0,
            'max_halt': 0,
            'completed': False
        }
        
        # Reset UI
        self.lbl_base_sim_time.config(text="Sim Time: --", fg="gray")
        self.lbl_base_total_wait.config(text="Total Wait: --", fg="gray")
        self.lbl_base_max_wait.config(text="Max Wait: --", fg="gray")
        self.lbl_base_halt.config(text="Halting: --", fg="gray")
        self.lbl_base_phase.config(text="Phase: -", fg="gray")
        self.lbl_base_status.config(text="Not Run", fg="gray")
        
        self.lbl_ai_sim_time.config(text="Sim Time: --", fg="gray")
        self.lbl_ai_total_wait.config(text="Total Wait: --", fg="gray")
        self.lbl_ai_max_wait.config(text="Max Wait: --", fg="gray")
        self.lbl_ai_halt.config(text="Halting: --", fg="gray")
        self.lbl_ai_phase.config(text="Phase: -", fg="gray")
        self.lbl_ai_status.config(text="Not Run", fg="gray")
        
        self.lbl_winner.config(text="")
        self.lbl_status.config(text="All data reset")
        
        print("🔄 All data reset")

    def start_simulation(self):
        """Khởi động simulation theo mode đã chọn"""
        if not self.model and self.mode_var.get() in ['ai', 'both']:
            self.lbl_status.config(text="Error: Model not found!")
            return

        self.stop_simulation()
        time.sleep(2)

        # Reset current tracking
        self.current_base_time = 0
        self.current_ai_time = 0
        self.current_base_total_wait = 0.0
        self.current_base_max_wait = 0.0
        self.current_base_halt = 0
        self.current_ai_total_wait = 0.0
        self.current_ai_max_wait = 0.0
        self.current_ai_halt = 0

        mode = self.mode_var.get()
        
        try:
            if mode == "both":
                print(f"\n⚡ PARALLEL MODE - Both Baseline & AI ({self.algo_name})")
                self.run_parallel_simulation()
            elif mode == "baseline":
                print("\n🛑 BASELINE ONLY MODE")
                self.run_baseline_only()
            else:  # ai
                print(f"\n🤖 AI ONLY MODE ({self.algo_name})")
                self.run_ai_only()
                
        except Exception as e:
            self.lbl_status.config(text=f"Error: {str(e)}")
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
            self.stop_simulation()

    def run_parallel_simulation(self):
        """Chạy cả 2 song song với SubprocVecEnv"""
        self.lbl_status.config(text="Initializing Parallel Environments...")
        self.root.update()
        
        print("\n" + "="*60)
        print(f"⚡ DUAL GUI MODE - {self.env_mode} - {self.algo_name}")
        print("="*60)
        
        # Tạo SubprocVecEnv với global factories
        print("🔧 Creating SubprocVecEnv with 2 environments...")
        self.parallel_env = SubprocVecEnv(
            [make_baseline_env_global, make_ai_env_global],
            start_method='spawn'
        )
        
        # Wrap với FreezeVecEnvWrapper
        print("🧊 Wrapping with FreezeVecEnvWrapper...")
        self.parallel_env = FreezeVecEnvWrapper(self.parallel_env)
        
        # Wrap VecNormalize chỉ cho AI (index 1) - CHỈ với Classic env
        if self.vec_stats_path and self.env_mode == "CLASSIC":
            print(f"📊 Loading VecNormalize stats...")
            self.parallel_env = VecNormalize.load(self.vec_stats_path, self.parallel_env)
            self.parallel_env.training = False
            self.parallel_env.norm_reward = False
        
        # VecFrameStack - CHỈ với Classic env
        frame_stack = CURRENT_CONFIG.get("frame_stack", 1)
        if frame_stack > 1:
            print(f"🎞️ Adding VecFrameStack (n_stack={frame_stack})...")
            self.parallel_env = VecFrameStack(self.parallel_env, n_stack=frame_stack)
        
        # Reset environments
        obs = self.parallel_env.reset()
        
        # Reset results cho run mới
        self.baseline_results = {
            'finish_time': None,
            'max_total_wait': 0.0,
            'max_wait': 0.0,
            'max_halt': 0,
            'completed': False
        }
        
        self.ai_results = {
            'finish_time': None,
            'max_total_wait': 0.0,
            'max_wait': 0.0,
            'max_halt': 0,
            'completed': False
        }
        
        print("="*60)
        print("✅ DUAL SIMULATION READY")
        print("🖥️  Baseline GUI: Port 8000")
        print("🖥️  AI GUI: Port 9000")
        print("="*60 + "\n")
        
        self.lbl_base_status.config(text="Running...", fg="blue")
        self.lbl_base_sim_time.config(fg="blue")
        self.lbl_base_total_wait.config(fg="blue")
        self.lbl_base_max_wait.config(fg="blue")
        self.lbl_base_halt.config(fg="blue")
        self.lbl_base_phase.config(fg="blue")
        
        self.lbl_ai_status.config(text="Running...", fg="blue")
        self.lbl_ai_sim_time.config(fg="blue")
        self.lbl_ai_total_wait.config(fg="blue")
        self.lbl_ai_max_wait.config(fg="blue")
        self.lbl_ai_halt.config(fg="blue")
        self.lbl_ai_phase.config(fg="blue")
        
        self.is_running = True
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.lbl_status.config(text=f"Running: DUAL GUI MODE ({self.algo_name})")
        
        # Bắt đầu loop
        self.run_parallel_steps(obs)

    def run_baseline_only(self):
        """Chạy chỉ Baseline với GUI"""
        self.lbl_status.config(text="Initializing Baseline...")
        self.root.update()
        
        print("\n" + "="*60)
        print("🛑 BASELINE ONLY MODE")
        print("="*60)
        
        # Tạo DummyVecEnv cho baseline
        print("🔧 Creating baseline environment...")
        baseline_env = DummyVecEnv([make_baseline_env_global])
        baseline_env = FreezeVecEnvWrapper(baseline_env)
        
        obs = baseline_env.reset()
        self.parallel_env = baseline_env
        
        print("✅ BASELINE READY")
        print("="*60 + "\n")
        
        self.lbl_base_status.config(text="Running...", fg="blue")
        self.lbl_base_sim_time.config(fg="blue")
        self.lbl_base_total_wait.config(fg="blue")
        self.lbl_base_max_wait.config(fg="blue")
        self.lbl_base_halt.config(fg="blue")
        self.lbl_base_phase.config(fg="blue")
        
        # Reset baseline results
        self.baseline_results = {
            'finish_time': None,
            'max_total_wait': 0.0,
            'max_wait': 0.0,
            'max_halt': 0,
            'completed': False
        }
        
        self.is_running = True
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.lbl_status.config(text="Running: BASELINE ONLY")
        
        self.run_single_baseline_steps(obs)

    def run_ai_only(self):
        """Chạy chỉ AI với GUI"""
        self.lbl_status.config(text="Initializing AI...")
        self.root.update()
        
        print("\n" + "="*60)
        print(f"🤖 AI ONLY MODE - {self.algo_name}")
        print("="*60)
        
        # Tạo DummyVecEnv cho AI
        print("🔧 Creating AI environment...")
        ai_env = DummyVecEnv([make_ai_env_global])
        ai_env = FreezeVecEnvWrapper(ai_env)
        
        # VecNormalize - CHỈ với Classic env
        if self.vec_stats_path and self.env_mode == "CLASSIC":
            print(f"📊 Loading VecNormalize stats...")
            ai_env = VecNormalize.load(self.vec_stats_path, ai_env)
            ai_env.training = False
            ai_env.norm_reward = False
        
        # VecFrameStack - CHỈ với Classic env
        frame_stack = CURRENT_CONFIG.get("frame_stack", 1)
        if frame_stack > 1:
            print(f"🎞️ Adding VecFrameStack (n_stack={frame_stack})...")
            ai_env = VecFrameStack(ai_env, n_stack=frame_stack)
        
        obs = ai_env.reset()
        self.parallel_env = ai_env
        
        print("✅ AI READY")
        print("="*60 + "\n")
        
        self.lbl_ai_status.config(text="Running...", fg="blue")
        self.lbl_ai_sim_time.config(fg="blue")
        self.lbl_ai_total_wait.config(fg="blue")
        self.lbl_ai_max_wait.config(fg="blue")
        self.lbl_ai_halt.config(fg="blue")
        self.lbl_ai_phase.config(fg="blue")
        
        # Reset AI results
        self.ai_results = {
            'finish_time': None,
            'max_total_wait': 0.0,
            'max_wait': 0.0,
            'max_halt': 0,
            'completed': False
        }
        
        self.is_running = True
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.lbl_status.config(text=f"Running: AI ONLY ({self.algo_name})")
        
        self.run_single_ai_steps(obs)

    def run_single_baseline_steps(self, obs):
        """Loop cho baseline only mode"""
        if not self.is_running:
            return
        
        try:
            if self.parallel_env.is_all_frozen():
                print("\n🏁 BASELINE HOÀN THÀNH")
                self.baseline_results['completed'] = True
                self.lbl_base_status.config(text="✅ Completed", fg="green")
                self.finalize_results()
                self.stop_simulation()
                return
            
            # Step baseline (action=0 for fixed timing)
            obs, rewards, dones, infos = self.parallel_env.step(np.array([0]))
            
            info = infos[0]
            self.current_base_time = info.get('simulation_time', info.get('sim_time', 0))
            self.current_base_total_wait = info.get('total_waiting_time', 0.0)
            self.current_base_max_wait = info.get('max_waiting_time', 0.0)
            self.current_base_halt = info.get('total_halting', 0)
            base_phase = info.get('current_phase', -1)
            
            if not self.baseline_results['completed']:
                if info.get('_frozen', False):
                    self.baseline_results['finish_time'] = self.current_base_time
                    self.baseline_results['completed'] = True
                    print(f"\n🏁 BASELINE FINISHED: {self.current_base_time:.1f}s")
                else:
                    self.baseline_results['max_total_wait'] = max(
                        self.baseline_results['max_total_wait'], 
                        self.current_base_total_wait
                    )
                    self.baseline_results['max_wait'] = max(
                        self.baseline_results['max_wait'], 
                        self.current_base_max_wait
                    )
                    self.baseline_results['max_halt'] = max(
                        self.baseline_results['max_halt'], 
                        self.current_base_halt
                    )
            
            self.update_ui_metrics(base_phase, -1)
            self.root.after(1, lambda: self.run_single_baseline_steps(obs))
            
        except Exception as e:
            print(f"❌ Error in baseline steps: {e}")
            import traceback
            traceback.print_exc()
            self.stop_simulation()

    def run_single_ai_steps(self, obs):
        """Loop cho AI only mode"""
        if not self.is_running:
            return
        
        try:
            if self.parallel_env.is_all_frozen():
                print("\n🏁 AI HOÀN THÀNH")
                self.ai_results['completed'] = True
                self.lbl_ai_status.config(text="✅ Completed", fg="green")
                self.finalize_results()
                self.stop_simulation()
                return
            
            # Step AI with model prediction
            action, _ = self.model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = self.parallel_env.step(action)
            
            info = infos[0]
            self.current_ai_time = info.get('simulation_time', info.get('sim_time', 0))
            self.current_ai_total_wait = info.get('total_waiting_time', 0.0)
            self.current_ai_max_wait = info.get('max_waiting_time', 0.0)
            self.current_ai_halt = info.get('total_halting', 0)
            ai_phase = info.get('current_phase', -1)
            
            if not self.ai_results['completed']:
                if info.get('_frozen', False):
                    self.ai_results['finish_time'] = self.current_ai_time
                    self.ai_results['completed'] = True
                    print(f"\n🏁 AI FINISHED: {self.current_ai_time:.1f}s")
                else:
                    self.ai_results['max_total_wait'] = max(
                        self.ai_results['max_total_wait'], 
                        self.current_ai_total_wait
                    )
                    self.ai_results['max_wait'] = max(
                        self.ai_results['max_wait'], 
                        self.current_ai_max_wait
                    )
                    self.ai_results['max_halt'] = max(
                        self.ai_results['max_halt'], 
                        self.current_ai_halt
                    )
            
            self.update_ui_metrics(-1, ai_phase)
            self.root.after(1, lambda: self.run_single_ai_steps(obs))
            
        except Exception as e:
            print(f"❌ Error in AI steps: {e}")
            import traceback
            traceback.print_exc()
            self.stop_simulation()

    def run_parallel_steps(self, obs):
        """Loop chạy parallel steps"""
        if not self.is_running:
            return
        
        try:
            if self.parallel_env.is_all_frozen():
                print("\n🏁 Cả 2 ENVIRONMENTS ĐÃ HOÀN THÀNH")
                self.baseline_results['completed'] = True
                self.ai_results['completed'] = True
                self.finalize_results()
                self.stop_simulation()
                return
            
            # CRITICAL FIX: Handle different action spaces
            if self.env_mode == "TD3":
                # TD3 uses CONTINUOUS action space (Box)
                action_base = np.array([[0.0]])  # Shape (1, action_dim)
                action_ai, _ = self.model.predict(obs[1:2], deterministic=True)
                
                # Ensure 2D shape
                if action_ai.ndim == 1:
                    action_ai = action_ai.reshape(1, -1)
                
                # Combine
                actions = np.vstack([action_base, action_ai])
                
            else:
                # Classic algorithms use DISCRETE action space
                action_base = 0
                action_ai, _ = self.model.predict(obs[1:2], deterministic=True)
                
                # Extract scalar
                if isinstance(action_ai, np.ndarray):
                    action_ai_scalar = int(action_ai.flatten()[0])
                else:
                    action_ai_scalar = int(action_ai)
                
                actions = np.array([action_base, action_ai_scalar])
            
            # Step
            obs, rewards, dones, infos = self.parallel_env.step(actions)
            
            # Rest of the code stays the same...
            info_base = infos[0]
            info_ai = infos[1]
            
            self.current_base_time = info_base.get('simulation_time', info_base.get('sim_time', 0))
            self.current_base_total_wait = info_base.get('total_waiting_time', 0.0)
            self.current_base_max_wait = info_base.get('max_waiting_time', 0.0)
            self.current_base_halt = info_base.get('total_halting', 0)
            base_phase = info_base.get('current_phase', -1)
            
            self.current_ai_time = info_ai.get('simulation_time', info_ai.get('sim_time', 0))
            self.current_ai_total_wait = info_ai.get('total_waiting_time', 0.0)
            self.current_ai_max_wait = info_ai.get('max_waiting_time', 0.0)
            self.current_ai_halt = info_ai.get('total_halting', 0)
            ai_phase = info_ai.get('current_phase', -1)
            
            if not self.baseline_results['completed']:
                if info_base.get('_frozen', False):
                    self.baseline_results['finish_time'] = self.current_base_time
                    self.baseline_results['completed'] = True
                    print(f"\n🏁 BASELINE FINISHED: {self.current_base_time:.1f}s")
                    self.lbl_base_status.config(text="✅ Completed", fg="green")
                else:
                    self.baseline_results['max_total_wait'] = max(
                        self.baseline_results['max_total_wait'], 
                        self.current_base_total_wait
                    )
                    self.baseline_results['max_wait'] = max(
                        self.baseline_results['max_wait'], 
                        self.current_base_max_wait
                    )
                    self.baseline_results['max_halt'] = max(
                        self.baseline_results['max_halt'], 
                        self.current_base_halt
                    )
            
            if not self.ai_results['completed']:
                if info_ai.get('_frozen', False):
                    self.ai_results['finish_time'] = self.current_ai_time
                    self.ai_results['completed'] = True
                    print(f"\n🏁 AI FINISHED: {self.current_ai_time:.1f}s")
                    self.lbl_ai_status.config(text="✅ Completed", fg="green")
                else:
                    self.ai_results['max_total_wait'] = max(
                        self.ai_results['max_total_wait'], 
                        self.current_ai_total_wait
                    )
                    self.ai_results['max_wait'] = max(
                        self.ai_results['max_wait'], 
                        self.current_ai_max_wait
                    )
                    self.ai_results['max_halt'] = max(
                        self.ai_results['max_halt'], 
                        self.current_ai_halt
                    )
            
            self.update_ui_metrics(base_phase, ai_phase)
            self.root.after(1, lambda: self.run_parallel_steps(obs))
            
        except Exception as e:
            print(f"❌ Error in parallel steps: {e}")
            import traceback
            traceback.print_exc()
            self.stop_simulation()


    def update_ui_metrics(self, base_phase=-1, ai_phase=-1):
        """Update UI với metrics realtime"""
        # BASELINE
        if self.baseline_results['completed']:
            if self.ai_results['completed']:
                sim_color = "green" if self.baseline_results['finish_time'] < self.ai_results['finish_time'] else "red"
                wait_color = "green" if self.baseline_results['max_total_wait'] < self.ai_results['max_total_wait'] else "red"
                max_wait_color = "green" if self.baseline_results['max_wait'] < self.ai_results['max_wait'] else "red"
                halt_color = "green" if self.baseline_results['max_halt'] < self.ai_results['max_halt'] else "red"
            else:
                sim_color = wait_color = max_wait_color = halt_color = "black"
            
            self.lbl_base_sim_time.config(text=f"Sim Time: {self.baseline_results['finish_time']:.1f}s", fg=sim_color)
            self.lbl_base_total_wait.config(text=f"Max Total Wait: {self.baseline_results['max_total_wait']:.1f}s", fg=wait_color)
            self.lbl_base_max_wait.config(text=f"Max Single Wait: {self.baseline_results['max_wait']:.1f}s", fg=max_wait_color)
            self.lbl_base_halt.config(text=f"Max Halting: {self.baseline_results['max_halt']} vehs", fg=halt_color)
            self.lbl_base_phase.config(text="Phase: DONE", fg="green")
        else:
            sim_color = "green" if self.current_base_time < self.current_ai_time else "red"
            wait_color = "green" if self.current_base_total_wait < self.current_ai_total_wait else "red"
            max_wait_color = "green" if self.current_base_max_wait < self.current_ai_max_wait else "red"
            halt_color = "green" if self.current_base_halt < self.current_ai_halt else "red"
            
            self.lbl_base_sim_time.config(text=f"Sim Time: {self.current_base_time:.1f}s", fg=sim_color)
            self.lbl_base_total_wait.config(text=f"Total Wait: {self.current_base_total_wait:.1f}s", fg=wait_color)
            self.lbl_base_max_wait.config(text=f"Max Wait: {self.current_base_max_wait:.1f}s", fg=max_wait_color)
            self.lbl_base_halt.config(text=f"Halting: {self.current_base_halt} vehs", fg=halt_color)
            self.lbl_base_phase.config(text=f"Phase: {base_phase}", fg="blue")
        
        # AI
        if self.ai_results['completed']:
            if self.baseline_results['completed']:
                sim_color = "green" if self.ai_results['finish_time'] < self.baseline_results['finish_time'] else "red"
                wait_color = "green" if self.ai_results['max_total_wait'] < self.baseline_results['max_total_wait'] else "red"
                max_wait_color = "green" if self.ai_results['max_wait'] < self.baseline_results['max_wait'] else "red"
                halt_color = "green" if self.ai_results['max_halt'] < self.baseline_results['max_halt'] else "red"
            else:
                sim_color = wait_color = max_wait_color = halt_color = "black"
            
            self.lbl_ai_sim_time.config(text=f"Sim Time: {self.ai_results['finish_time']:.1f}s", fg=sim_color)
            self.lbl_ai_total_wait.config(text=f"Max Total Wait: {self.ai_results['max_total_wait']:.1f}s", fg=wait_color)
            self.lbl_ai_max_wait.config(text=f"Max Single Wait: {self.ai_results['max_wait']:.1f}s", fg=max_wait_color)
            self.lbl_ai_halt.config(text=f"Max Halting: {self.ai_results['max_halt']} vehs", fg=halt_color)
            self.lbl_ai_phase.config(text="Phase: DONE", fg="green")
        else:
            sim_color = "green" if self.current_ai_time < self.current_base_time else "red"
            wait_color = "green" if self.current_ai_total_wait < self.current_base_total_wait else "red"
            max_wait_color = "green" if self.current_ai_max_wait < self.current_base_max_wait else "red"
            halt_color = "green" if self.current_ai_halt < self.current_base_halt else "red"
            
            self.lbl_ai_sim_time.config(text=f"Sim Time: {self.current_ai_time:.1f}s", fg=sim_color)
            self.lbl_ai_total_wait.config(text=f"Total Wait: {self.current_ai_total_wait:.1f}s", fg=wait_color)
            self.lbl_ai_max_wait.config(text=f"Max Wait: {self.current_ai_max_wait:.1f}s", fg=max_wait_color)
            self.lbl_ai_halt.config(text=f"Halting: {self.current_ai_halt} vehs", fg=halt_color)
            self.lbl_ai_phase.config(text=f"Phase: {ai_phase}", fg="blue")

    def finalize_results(self):
        """Hiển thị kết quả cuối cùng"""
        self.update_ui_metrics()
        
        if self.baseline_results['completed'] and self.ai_results['completed']:
            time_diff = abs(self.ai_results['finish_time'] - self.baseline_results['finish_time'])
            
            if self.ai_results['finish_time'] < self.baseline_results['finish_time']:
                winner_text = f"🏆 AI WINS! (Faster by {time_diff:.1f}s)"
                winner_color = "green"
            elif self.ai_results['finish_time'] > self.baseline_results['finish_time']:
                winner_text = f"🏆 BASELINE WINS! (Faster by {time_diff:.1f}s)"
                winner_color = "red"
            else:
                winner_text = "🤝 TIE!"
                winner_color = "blue"
            
            self.lbl_winner.config(text=winner_text, fg=winner_color)
            
            print("\n" + "="*60)
            print("🏁 FINAL COMPARISON")
            print("="*60)
            print(f"  Baseline: {self.baseline_results['finish_time']:.1f}s")
            print(f"  AI Agent: {self.ai_results['finish_time']:.1f}s")
            print(f"  {winner_text}")
            print("="*60 + "\n")

    def stop_simulation(self):
        """Stop và cleanup"""
        print("\n🛑 Stopping simulation...")
        self.is_running = False
        
        if self.parallel_env:
            try:
                print("🔄 Closing parallel environments...")
                self.parallel_env.close()
                del self.parallel_env
                self.parallel_env = None
            except Exception as e:
                print(f"⚠️ Error closing parallel envs: {e}")
        
        try:
            traci.close(False)
        except:
            pass
        
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.lbl_status.config(text="Stopped")
        print("✅ Cleanup complete\n")

if __name__ == "__main__":
    if 'SUMO_HOME' in os.environ:
        tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
        sys.path.append(tools)
    else:
        sys.path.append(r"C:\Program Files (x86)\Eclipse\Sumo\tools")

    root = tk.Tk()
    app = FlexibleSumoDashboard(root)
    root.mainloop()