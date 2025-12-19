import tkinter as tk
from tkinter import ttk
import os
import sys
import traci
import numpy as np
from pathlib import Path
from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize, VecFrameStack
import time

# Import custom classes
from utils.env import SumoEnv

# Import freeze wrapper - thêm vào đầu file hoặc trong cùng file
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
SUMOCFG_PATH = r".\utils\environments\edited_env\env.sumocfg"
TLS_ID = "J25"
LOG_DIR = "logs" 
AVAILABLE_ALGOS = ["PPO", "A2C", "DQN"]
FRAME_STACK = 3

# --- GLOBAL FACTORY FUNCTIONS (for SubprocVecEnv pickling) ---
def make_baseline_env_global():
    """Global factory for baseline - picklable"""
    env = SumoEnv(
        sumocfg_path=SUMOCFG_PATH,
        tls_id=TLS_ID,
        gui=True,
        is_test=True,
        base_line_test=True,
        port_seed=8000,
        algo_name="baseline",
        is_evaluate=True,
        log_each_step=False
    )
    # Wrap với FreezeWrapper
    env = FreezeWrapper(env)
    return env

def make_ai_env_global(algo_name="A2C"):
    """Global factory for AI - picklable"""
    def _make():
        env = SumoEnv(
            sumocfg_path=SUMOCFG_PATH,
            tls_id=TLS_ID,
            gui=True,
            is_test=True,
            base_line_test=False,
            port_seed=9000,
            algo_name=algo_name,
            is_evaluate=True,
            log_each_step=False
        )
        # Wrap với FreezeWrapper
        env = FreezeWrapper(env)
        return env
    return _make

class FlexibleSumoDashboard:
    def __init__(self, root):
        self.root = root
        self.algo_name = AVAILABLE_ALGOS[1]  # Default: A2C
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
        
        dash_w = 580
        dash_h = 700
        dash_x = (screen_width - dash_w) // 2
        dash_y = screen_height - dash_h - 50

        self.root.geometry(f"{dash_w}x{dash_h}+{dash_x}+{dash_y}")
        
        # --- LOAD MODEL ---
        self.model, self.vec_stats_path = self.load_model_and_stats(self.algo_name)
        
        # --- UI ---
        self.create_ui()

    def create_ui(self):
        lbl_title = tk.Label(self.root, text=f"AI Traffic Control - Dual GUI Comparison", font=("Arial", 14, "bold"))
        lbl_title.pack(pady=10)
        
        # ==================== ALGORITHM SELECTION ====================
        frame_algo = tk.LabelFrame(self.root, text="🤖 Select AI Algorithm", font=("Arial", 10, "bold"))
        frame_algo.pack(fill="x", padx=10, pady=5)
        
        self.algo_var = tk.StringVar(value=self.algo_name)
        
        algo_frame_inner = tk.Frame(frame_algo)
        algo_frame_inner.pack(pady=5)
        
        for algo in AVAILABLE_ALGOS:
            tk.Radiobutton(
                algo_frame_inner, 
                text=algo, 
                variable=self.algo_var, 
                value=algo,
                font=("Arial", 10),
                command=self.on_algo_change
            ).pack(side="left", padx=15)
        
        # ==================== MODE SELECTION ====================
        frame_mode = tk.LabelFrame(self.root, text="🎯 Select Simulation Mode", font=("Arial", 10, "bold"))
        frame_mode.pack(fill="x", padx=10, pady=5)
        
        self.mode_var = tk.StringVar(value="both")
        
        tk.Radiobutton(frame_mode, text="⚡ Run Both (Parallel - Dual GUI)", variable=self.mode_var, value="both", 
                      font=("Arial", 10), command=self.on_mode_change).pack(anchor="w", padx=20, pady=2)
        tk.Radiobutton(frame_mode, text="🛑 Run Baseline Only", variable=self.mode_var, value="baseline",
                      font=("Arial", 10), command=self.on_mode_change).pack(anchor="w", padx=20, pady=2)
        tk.Radiobutton(frame_mode, text="🤖 Run AI Only", variable=self.mode_var, value="ai",
                      font=("Arial", 10), command=self.on_mode_change).pack(anchor="w", padx=20, pady=2)
        
        # ==================== INFO PANEL ====================
        self.frame_info = tk.LabelFrame(self.root, text="ℹ️ Mode Info", font=("Arial", 10, "bold"))
        self.frame_info.pack(fill="x", padx=10, pady=5)
        
        self.info_text_label = tk.Label(
            self.frame_info,
            text="🖥️ CẢ 2 GUI hiển thị đồng thời (Baseline & AI)\n"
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
        frame_base = tk.LabelFrame(frame_compare, text="🛑 BASELINE (Fixed)", fg="red", font=("Arial", 10, "bold"))
        frame_base.pack(side="left", fill="both", expand=True, padx=2)
        
        self.lbl_base_sim_time = tk.Label(frame_base, text="Sim Time: --", font=("Arial", 10, "bold"), fg="gray")
        self.lbl_base_sim_time.pack(pady=3)
        
        self.lbl_base_total_wait = tk.Label(frame_base, text="Total Wait: --", font=("Arial", 10), fg="gray")
        self.lbl_base_total_wait.pack(pady=3)
        
        self.lbl_base_max_wait = tk.Label(frame_base, text="Max Wait: --", font=("Arial", 10), fg="gray")
        self.lbl_base_max_wait.pack(pady=3)
        
        self.lbl_base_halt = tk.Label(frame_base, text="Halting: --", font=("Arial", 10), fg="gray")
        self.lbl_base_halt.pack(pady=3)
        
        self.lbl_base_phase = tk.Label(frame_base, text="Phase: -", font=("Courier", 9), fg="gray")
        self.lbl_base_phase.pack(pady=3)
        
        self.lbl_base_status = tk.Label(frame_base, text="Not Run", font=("Arial", 9, "bold"), fg="gray")
        self.lbl_base_status.pack(pady=5)

        # -------------------- AI (RIGHT) --------------------
        frame_ai = tk.LabelFrame(frame_compare, text=f"🤖 AI AGENT ({self.algo_name})", fg="blue", font=("Arial", 10, "bold"))
        frame_ai.pack(side="right", fill="both", expand=True, padx=2)
        
        self.frame_ai = frame_ai
        
        self.lbl_ai_sim_time = tk.Label(frame_ai, text="Sim Time: --", font=("Arial", 10, "bold"), fg="gray")
        self.lbl_ai_sim_time.pack(pady=3)
        
        self.lbl_ai_total_wait = tk.Label(frame_ai, text="Total Wait: --", font=("Arial", 10), fg="gray")
        self.lbl_ai_total_wait.pack(pady=3)
        
        self.lbl_ai_max_wait = tk.Label(frame_ai, text="Max Wait: --", font=("Arial", 10), fg="gray")
        self.lbl_ai_max_wait.pack(pady=3)
        
        self.lbl_ai_halt = tk.Label(frame_ai, text="Halting: --", font=("Arial", 10), fg="gray")
        self.lbl_ai_halt.pack(pady=3)
        
        self.lbl_ai_phase = tk.Label(frame_ai, text="Phase: -", font=("Courier", 9), fg="gray")
        self.lbl_ai_phase.pack(pady=3)
        
        self.lbl_ai_status = tk.Label(frame_ai, text="Not Run", font=("Arial", 9, "bold"), fg="gray")
        self.lbl_ai_status.pack(pady=5)
        
        # ==================== WINNER ====================
        self.lbl_winner = tk.Label(self.root, text="", font=("Arial", 12, "bold"))
        self.lbl_winner.pack(pady=8)
        
        # ==================== CONTROLS ====================
        frame_ctrl = tk.Frame(self.root)
        frame_ctrl.pack(fill="x", padx=10, pady=10)
        
        self.btn_start = tk.Button(frame_ctrl, text="▶ START DUAL SIMULATION", command=self.start_simulation, 
                                   bg="#5cb85c", fg="white", font=("Arial", 11, "bold"), height=2)
        self.btn_start.pack(fill="x", pady=2)
        
        self.btn_stop = tk.Button(frame_ctrl, text="⏹ STOP", command=self.stop_simulation, 
                                 bg="#d9534f", fg="white", state="disabled")
        self.btn_stop.pack(fill="x", pady=2)
        
        self.btn_reset = tk.Button(frame_ctrl, text="🔄 RESET ALL DATA", command=self.reset_all_data,
                                   bg="#f0ad4e", fg="white")
        self.btn_reset.pack(fill="x", pady=2)

        # ==================== STATUS ====================
        self.lbl_status = tk.Label(self.root, text="Ready", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.lbl_status.pack(side=tk.BOTTOM, fill=tk.X)

    def on_algo_change(self):
        """Callback khi thay đổi algorithm"""
        new_algo = self.algo_var.get()
        
        if self.is_running:
            self.lbl_status.config(text="⚠️ Stop simulation first to change algorithm!")
            self.algo_var.set(self.algo_name)
            return
        
        old_algo = self.algo_name
        self.algo_name = new_algo
        
        self.model, self.vec_stats_path = self.load_model_and_stats(self.algo_name)
        
        if not self.model:
            self.lbl_status.config(text=f"❌ Model {self.algo_name} not found!")
            self.algo_name = old_algo
            self.algo_var.set(old_algo)
            self.model, self.vec_stats_path = self.load_model_and_stats(self.algo_name)
        else:
            self.root.title(f"Dual GUI Comparison: Baseline vs AI ({self.algo_name})")
            self.frame_ai.config(text=f"🤖 AI AGENT ({self.algo_name})")
            self.lbl_status.config(text=f"✅ Switched to {self.algo_name}")
            
            # Chỉ reset AI results nếu chưa có dữ liệu
            if not self.ai_results['completed']:
                self.lbl_ai_sim_time.config(text="Sim Time: --", fg="gray")
                self.lbl_ai_total_wait.config(text="Total Wait: --", fg="gray")
                self.lbl_ai_max_wait.config(text="Max Wait: --", fg="gray")
                self.lbl_ai_halt.config(text="Halting: --", fg="gray")
                self.lbl_ai_phase.config(text="Phase: -", fg="gray")
                self.lbl_ai_status.config(text="Not Run", fg="gray")
            
            print(f"🔄 Switched to {self.algo_name}")

    def on_mode_change(self):
        """Callback khi thay đổi mode"""
        mode = self.mode_var.get()
        
        if mode == "both":
            info_text = ("🖥️ CẢ 2 GUI hiển thị đồng thời (Baseline & AI)\n"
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
            return None, None
        zips = list(checkpoints.glob("*.zip"))
        if not zips: 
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
        
        algo_map = {"PPO": PPO, "A2C": A2C, "DQN": DQN}
        model = algo_map[algo].load(model_path)
        return model, vec_file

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

        # Reset current tracking (không reset results để giữ lịch sử)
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
                print("\n⚡ PARALLEL MODE - Both Baseline & AI")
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
        print("⚡ DUAL GUI MODE - SubprocVecEnv")
        print("="*60)
        
        # Tạo SubprocVecEnv với global factories (picklable)
        print("🔧 Creating SubprocVecEnv with 2 environments...")
        ai_factory = make_ai_env_global(self.algo_name)
        self.parallel_env = SubprocVecEnv(
            [make_baseline_env_global, ai_factory],
            start_method='spawn'
        )
        
        # Wrap với FreezeVecEnvWrapper để track frozen states
        print("🧊 Wrapping with FreezeVecEnvWrapper...")
        self.parallel_env = FreezeVecEnvWrapper(self.parallel_env)
        
        # Wrap VecNormalize chỉ cho AI (index 1)
        if self.vec_stats_path:
            print(f"📊 Loading VecNormalize stats...")
            self.parallel_env = VecNormalize.load(self.vec_stats_path, self.parallel_env)
            self.parallel_env.training = False
            self.parallel_env.norm_reward = False
        
        print(f"🎞️ Adding VecFrameStack (n_stack={FRAME_STACK})...")
        self.parallel_env = VecFrameStack(self.parallel_env, n_stack=FRAME_STACK)
        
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
        self.lbl_status.config(text="Running: DUAL GUI MODE")
        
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
        
        # Reset baseline results cho run mới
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
        ai_factory = make_ai_env_global(self.algo_name)
        ai_env = DummyVecEnv([ai_factory])
        ai_env = FreezeVecEnvWrapper(ai_env)
        
        if self.vec_stats_path:
            print(f"📊 Loading VecNormalize stats...")
            ai_env = VecNormalize.load(self.vec_stats_path, ai_env)
            ai_env.training = False
            ai_env.norm_reward = False
        
        print(f"🎞️ Adding VecFrameStack (n_stack={FRAME_STACK})...")
        ai_env = VecFrameStack(ai_env, n_stack=FRAME_STACK)
        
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
        
        # Reset AI results cho run mới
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
                    print(f"   Max Total Wait: {self.baseline_results['max_total_wait']:.1f}s")
                    print(f"   Max Single Wait: {self.baseline_results['max_wait']:.1f}s")
                    print(f"   Max Halting: {self.baseline_results['max_halt']} vehs")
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
                    print(f"   Max Total Wait: {self.ai_results['max_total_wait']:.1f}s")
                    print(f"   Max Single Wait: {self.ai_results['max_wait']:.1f}s")
                    print(f"   Max Halting: {self.ai_results['max_halt']} vehs")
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
        """Loop chạy parallel steps với SubprocVecEnv"""
        if not self.is_running:
            return
        
        try:
            # Check if all environments frozen
            if self.parallel_env.is_all_frozen():
                print("\n🏁 CẢ 2 ENVIRONMENTS ĐÃ HOÀN THÀNH")
                self.baseline_results['completed'] = True
                self.ai_results['completed'] = True
                self.finalize_results()
                self.stop_simulation()
                return
            
            # Prepare actions cho cả 2
            action_base = np.array([0])  # Baseline dùng action 0 (fixed timing)
            action_ai, _ = self.model.predict(obs[1:2], deterministic=True)  # AI prediction
            
            # Combine actions: [baseline_action, ai_action]
            actions = np.array([action_base[0], action_ai[0]])
            
            # Step cả 2 environments cùng lúc
            obs, rewards, dones, infos = self.parallel_env.step(actions)
            
            # Extract info từ cả 2 environments
            info_base = infos[0]
            info_ai = infos[1]
            
            # Lấy metrics từ baseline (index 0)
            self.current_base_time = info_base.get('simulation_time', info_base.get('sim_time', 0))
            self.current_base_total_wait = info_base.get('total_waiting_time', 0.0)
            self.current_base_max_wait = info_base.get('max_waiting_time', 0.0)
            self.current_base_halt = info_base.get('total_halting', 0)
            base_phase = info_base.get('current_phase', -1)
            
            # Lấy metrics từ AI (index 1)
            self.current_ai_time = info_ai.get('simulation_time', info_ai.get('sim_time', 0))
            self.current_ai_total_wait = info_ai.get('total_waiting_time', 0.0)
            self.current_ai_max_wait = info_ai.get('max_waiting_time', 0.0)
            self.current_ai_halt = info_ai.get('total_halting', 0)
            ai_phase = info_ai.get('current_phase', -1)
            
            # Track max values cho baseline
            if not self.baseline_results['completed']:
                if info_base.get('_frozen', False):  # Check frozen flag
                    # Just froze - finalize baseline
                    self.baseline_results['finish_time'] = self.current_base_time
                    self.baseline_results['completed'] = True
                    print(f"\n🏁 BASELINE FINISHED: {self.current_base_time:.1f}s")
                    print(f"   Max Total Wait: {self.baseline_results['max_total_wait']:.1f}s")
                    print(f"   Max Single Wait: {self.baseline_results['max_wait']:.1f}s")
                    print(f"   Max Halting: {self.baseline_results['max_halt']} vehs")
                    self.lbl_base_status.config(text="✅ Completed", fg="green")
                else:
                    # Still running - update max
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
            
            # Track max values cho AI
            if not self.ai_results['completed']:
                if info_ai.get('_frozen', False):  # Check frozen flag
                    # Just froze - finalize AI
                    self.ai_results['finish_time'] = self.current_ai_time
                    self.ai_results['completed'] = True
                    print(f"\n🏁 AI FINISHED: {self.current_ai_time:.1f}s")
                    print(f"   Max Total Wait: {self.ai_results['max_total_wait']:.1f}s")
                    print(f"   Max Single Wait: {self.ai_results['max_wait']:.1f}s")
                    print(f"   Max Halting: {self.ai_results['max_halt']} vehs")
                    self.lbl_ai_status.config(text="✅ Completed", fg="green")
                else:
                    # Still running - update max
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
            
            # Update UI
            self.update_ui_metrics(base_phase, ai_phase)
            
            # Continue loop
            self.root.after(1, lambda: self.run_parallel_steps(obs))
            
        except Exception as e:
            print(f"❌ Error in parallel steps: {e}")
            import traceback
            traceback.print_exc()
            self.stop_simulation()

    def update_ui_metrics(self, base_phase=-1, ai_phase=-1):
        """Update UI với metrics realtime và so sánh"""
        # BASELINE
        if self.baseline_results['completed']:
            # Hiển thị kết quả final
            if self.ai_results['completed']:
                sim_color = "green" if self.baseline_results['finish_time'] < self.ai_results['finish_time'] else "red"
                wait_color = "green" if self.baseline_results['max_total_wait'] < self.ai_results['max_total_wait'] else "red"
                max_wait_color = "green" if self.baseline_results['max_wait'] < self.ai_results['max_wait'] else "red"
                halt_color = "green" if self.baseline_results['max_halt'] < self.ai_results['max_halt'] else "red"
            else:
                sim_color = wait_color = max_wait_color = halt_color = "black"
            
            self.lbl_base_sim_time.config(
                text=f"Sim Time: {self.baseline_results['finish_time']:.1f}s", 
                fg=sim_color
            )
            self.lbl_base_total_wait.config(
                text=f"Max Total Wait: {self.baseline_results['max_total_wait']:.1f}s",
                fg=wait_color
            )
            self.lbl_base_max_wait.config(
                text=f"Max Single Wait: {self.baseline_results['max_wait']:.1f}s",
                fg=max_wait_color
            )
            self.lbl_base_halt.config(
                text=f"Max Halting: {self.baseline_results['max_halt']} vehs",
                fg=halt_color
            )
            self.lbl_base_phase.config(text="Phase: DONE", fg="green")
        else:
            # Hiển thị realtime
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
            # Hiển thị kết quả final
            if self.baseline_results['completed']:
                sim_color = "green" if self.ai_results['finish_time'] < self.baseline_results['finish_time'] else "red"
                wait_color = "green" if self.ai_results['max_total_wait'] < self.baseline_results['max_total_wait'] else "red"
                max_wait_color = "green" if self.ai_results['max_wait'] < self.baseline_results['max_wait'] else "red"
                halt_color = "green" if self.ai_results['max_halt'] < self.baseline_results['max_halt'] else "red"
            else:
                sim_color = wait_color = max_wait_color = halt_color = "black"
            
            self.lbl_ai_sim_time.config(
                text=f"Sim Time: {self.ai_results['finish_time']:.1f}s",
                fg=sim_color
            )
            self.lbl_ai_total_wait.config(
                text=f"Max Total Wait: {self.ai_results['max_total_wait']:.1f}s",
                fg=wait_color
            )
            self.lbl_ai_max_wait.config(
                text=f"Max Single Wait: {self.ai_results['max_wait']:.1f}s",
                fg=max_wait_color
            )
            self.lbl_ai_halt.config(
                text=f"Max Halting: {self.ai_results['max_halt']} vehs",
                fg=halt_color
            )
            self.lbl_ai_phase.config(text="Phase: DONE", fg="green")
        else:
            # Hiển thị realtime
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