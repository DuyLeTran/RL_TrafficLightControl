import tkinter as tk
from tkinter import ttk
import os
import sys
import traci
import numpy as np
from pathlib import Path
from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import time

# Import class môi trường
from utils.env import SumoEnv

# --- CẤU HÌNH ---
SUMOCFG_PATH = r".\utils\environments\edited_env\env.sumocfg"
TLS_ID = "J25"
LOG_DIR = "logs" 
ALGO_NAME = "A2C"

class DualSumoDashboard:
    def __init__(self, root):
        self.current_ai_time = 0 
        self.current_base_time = 0
        self.root = root
        self.root.title(f"Comparison: Baseline vs AI ({ALGO_NAME})")
        self.is_running = False
        
        # Tracking environments
        self.env_base = None
        self.env_ai = None
        self.obs_ai = None
        
        # 🏁 Tracking finish times
        self.baseline_finish_time = None
        self.ai_finish_time = None
        self.baseline_done = False
        self.ai_done = False
        
        # --- 1. TỰ ĐỘNG TÍNH TOÁN LAYOUT ---
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        
        self.sumo_w = int(screen_width * 0.45)
        self.sumo_h = int(screen_height * 0.8)
        
        dash_w = 520
        dash_h = 680
        dash_x = (screen_width - dash_w) // 2
        dash_y = screen_height - dash_h - 50

        self.root.geometry(f"{dash_w}x{dash_h}+{dash_x}+{dash_y}")
        
        # --- 2. LOAD MODEL ---
        self.model, self.vec_stats_path = self.load_model_and_stats(ALGO_NAME)
        
        # --- 3. UI COMPONENTS ---
        self.create_ui()

    def create_ui(self):
        lbl_title = tk.Label(self.root, text=f"AI Traffic Control Comparison", font=("Arial", 14, "bold"))
        lbl_title.pack(pady=10)
        
        frame_compare = tk.Frame(self.root)
        frame_compare.pack(fill="both", expand=True, padx=5)
        
        # ==================== BASELINE (LEFT) ====================
        frame_base = tk.LabelFrame(frame_compare, text="🛑 BASELINE (Fixed)", fg="red", font=("Arial", 10, "bold"))
        frame_base.pack(side="left", fill="both", expand=True, padx=2)
        
        # 🕐 Simulation Time
        self.lbl_base_sim_time = tk.Label(frame_base, text="Sim Time: 0.0s", font=("Arial", 10, "bold"), fg="blue")
        self.lbl_base_sim_time.pack(pady=3)
        
        # Metrics
        self.lbl_base_wait = tk.Label(frame_base, text="Wait Time: 0.0s", font=("Arial", 10))
        self.lbl_base_wait.pack(pady=3)
        self.lbl_base_queue = tk.Label(frame_base, text="Halting: 0 vehs", font=("Arial", 10))
        self.lbl_base_queue.pack(pady=3)
        self.lbl_base_phase = tk.Label(frame_base, text="Phase: -", font=("Courier", 9))
        self.lbl_base_phase.pack(pady=3)
        
        # Finish status
        self.lbl_base_finish = tk.Label(frame_base, text="", font=("Arial", 9, "bold"), fg="green")
        self.lbl_base_finish.pack(pady=5)

        # ==================== AI (RIGHT) ====================
        frame_ai = tk.LabelFrame(frame_compare, text=f"🤖 AI AGENT ({ALGO_NAME})", fg="blue", font=("Arial", 10, "bold"))
        frame_ai.pack(side="right", fill="both", expand=True, padx=2)
        
        # 🕐 Simulation Time
        self.lbl_ai_sim_time = tk.Label(frame_ai, text="Sim Time: 0.0s", font=("Arial", 10, "bold"), fg="blue")
        self.lbl_ai_sim_time.pack(pady=3)
        
        # Metrics
        self.lbl_ai_wait = tk.Label(frame_ai, text="Wait Time: 0.0s", font=("Arial", 10))
        self.lbl_ai_wait.pack(pady=3)
        self.lbl_ai_queue = tk.Label(frame_ai, text="Halting: 0 vehs", font=("Arial", 10))
        self.lbl_ai_queue.pack(pady=3)
        self.lbl_ai_phase = tk.Label(frame_ai, text="Phase: -", font=("Courier", 9))
        self.lbl_ai_phase.pack(pady=3)
        
        # Finish status
        self.lbl_ai_finish = tk.Label(frame_ai, text="", font=("Arial", 9, "bold"), fg="green")
        self.lbl_ai_finish.pack(pady=5)
        
        # 🏆 Winner announcement
        self.lbl_winner = tk.Label(self.root, text="", font=("Arial", 12, "bold"), fg="green")
        self.lbl_winner.pack(pady=8)
        
        # Speed Control
        frame_speed = tk.LabelFrame(self.root, text="Speed Control")
        frame_speed.pack(fill="x", padx=10, pady=5)
        self.speed_var = tk.IntVar(value=50)
        tk.Scale(frame_speed, from_=0, to=200, orient="horizontal", variable=self.speed_var, label="Delay (ms)").pack(fill="x")

        # Controls
        frame_ctrl = tk.Frame(self.root)
        frame_ctrl.pack(fill="x", padx=10, pady=10)
        
        self.btn_start = tk.Button(frame_ctrl, text="▶ START DUAL SIMULATION", command=self.start_dual_sim, bg="#5cb85c", fg="white", font=("Arial", 11, "bold"), height=2)
        self.btn_start.pack(fill="x", pady=2)
        
        tk.Button(frame_ctrl, text="⏹ STOP ALL", command=self.stop_dual_sim, bg="#d9534f", fg="white").pack(fill="x", pady=2)

        # Status
        self.lbl_status = tk.Label(self.root, text="Ready", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.lbl_status.pack(side=tk.BOTTOM, fill=tk.X)

    def load_model_and_stats(self, algo):
        """Load model và stats"""
        log_path = Path(LOG_DIR) / algo / "callbacks"
        
        checkpoints = log_path / "checkpoints"
        if not checkpoints.exists():
            return None, None
        zips = list(checkpoints.glob("*.zip"))
        if not zips: return None, None
        model_path = max(zips, key=lambda f: f.stat().st_mtime)
        
        vec_path = log_path / "vecnormalize_stats"
        vec_file = None
        if vec_path.exists():
            v_files = list(vec_path.glob(f"{algo}_sumo_*.zip"))
            if v_files:
                vec_file = max(v_files, key=lambda f: f.stat().st_mtime)
        
        print(f"Loaded Model: {model_path.name}")
        if vec_file: print(f"Loaded Stats: {vec_file.name}")
        
        algo_map = {"PPO": PPO, "A2C": A2C, "DQN": DQN}
        model = algo_map[algo].load(model_path)
        return model, vec_file

    def make_env_instance(self, is_baseline, port_offset):
        """Tạo environment instance"""
        env = SumoEnv(
            sumocfg_path=SUMOCFG_PATH,
            tls_id=TLS_ID,
            gui=True,
            is_test=True,
            base_line_test=is_baseline,
            port_seed=9999 + port_offset,
            algo_name=ALGO_NAME,
            log_each_step=False  # 🚀 TẮT LOGGING để tăng tốc
        )
        return env

    def start_dual_sim(self):
        """Khởi động dual simulation với sequential initialization"""
        if not self.model:
            self.lbl_status.config(text="Error: Model not found!")
            return

        # Stop any existing simulation first
        self.stop_dual_sim()
        time.sleep(2)

        # Reset tracking
        self.baseline_finish_time = None
        self.ai_finish_time = None
        self.baseline_done = False
        self.ai_done = False
        self.current_base_time = 0
        self.current_ai_time = 0
        
        # Reset UI
        self.lbl_base_sim_time.config(text="Sim Time: 0.0s", fg="blue")
        self.lbl_ai_sim_time.config(text="Sim Time: 0.0s", fg="blue")
        self.lbl_base_finish.config(text="")
        self.lbl_ai_finish.config(text="")
        self.lbl_winner.config(text="")

        self.lbl_status.config(text="Initializing Baseline Environment...")
        self.root.update()

        try:
            # === STEP 1: Khởi tạo BASELINE ===
            print("\n" + "="*60)
            print("🔵 INITIALIZING BASELINE ENVIRONMENT")
            print("="*60)
            
            self.env_base = self.make_env_instance(is_baseline=True, port_offset=0)
            self.env_base.reset()
            
            if not hasattr(self.env_base, 'label'):
                raise RuntimeError("Baseline env không có label!")
            
            print(f"✅ Baseline initialized with label: {self.env_base.label}")
            time.sleep(2)
            
            # === STEP 2: Khởi tạo AI ===
            self.lbl_status.config(text="Initializing AI Environment...")
            self.root.update()
            
            print("\n" + "="*60)
            print("🟢 INITIALIZING AI ENVIRONMENT")
            print("="*60)
            
            raw_env_ai = self.make_env_instance(is_baseline=False, port_offset=100)
            self.env_ai = DummyVecEnv([lambda: raw_env_ai])
            
            if self.vec_stats_path:
                self.env_ai = VecNormalize.load(self.vec_stats_path, self.env_ai)
                self.env_ai.training = False
                self.env_ai.norm_reward = False

            self.obs_ai = self.env_ai.reset()
            
            real_ai_env = self.env_ai.venv.envs[0] if hasattr(self.env_ai, 'venv') else self.env_ai.envs[0]
            if not hasattr(real_ai_env, 'label'):
                raise RuntimeError("AI env không có label!")
            
            print(f"✅ AI initialized with label: {real_ai_env.label}")
            
            # === STEP 3: Verify connections ===
            print("\n" + "="*60)
            print("🔍 VERIFYING CONNECTIONS")
            print("="*60)
            
            try:
                traci.switch(self.env_base.label)
                print(f"✅ Baseline connection OK: {self.env_base.label}")
            except Exception as e:
                raise RuntimeError(f"Baseline connection failed: {e}")
            
            try:
                traci.switch(real_ai_env.label)
                print(f"✅ AI connection OK: {real_ai_env.label}")
            except Exception as e:
                raise RuntimeError(f"AI connection failed: {e}")
            
            print("="*60)
            print("✅ ALL SYSTEMS GO!")
            print("="*60 + "\n")

            self.is_running = True
            self.btn_start.config(state="disabled")
            self.lbl_status.config(text="Running Simulation...")
            
            self.run_step()

        except Exception as e:
            self.lbl_status.config(text=f"Error: {str(e)}")
            print(f"❌ Error in start_dual_sim: {e}")
            import traceback
            traceback.print_exc()
            self.stop_dual_sim()

    def safe_switch_connection(self, env):
        """Switch connection an toàn"""
        try:
            if hasattr(env, 'label'):
                traci.switch(env.label)
                return traci.isLoaded()
        except (traci.exceptions.TraCIException, KeyError) as e:
            print(f"⚠️ Cannot switch to {getattr(env, 'label', 'unknown')}: {e}")
            return False
        except Exception as e:
            print(f"⚠️ Unexpected error switching: {e}")
            return False
        return False

    def run_step(self):
        """Chạy một step của dual simulation - OPTIMIZED + INDEPENDENT"""
        if not self.is_running: 
            return
        
        delay = self.speed_var.get()
        
        # 🚀 OPTIMIZATION: Batch nhiều steps hơn khi speed cao
        if delay == 0:
            steps = 50  # Cực nhanh
            real_delay = 1
        elif delay < 20:
            steps = 20  # Nhanh
            real_delay = 10
        elif delay < 50:
            steps = 10  # Trung bình
            real_delay = delay
        else:
            steps = 5   # Chậm (xem chi tiết)
            real_delay = delay

        try:
            # --- CHẠY MÔ PHỎNG BATCH (INDEPENDENT) ---
            for step_idx in range(steps):
                # 🔵 Baseline step (chỉ chạy nếu chưa done)
                if not self.baseline_done:
                    if not self.safe_switch_connection(self.env_base):
                        print("❌ Baseline connection lost")
                        self.baseline_done = True
                    else:
                        _, _, done_base, _, info_base = self.env_base.step(None)
                        self.current_base_time = info_base.get('simulation_time', 0)
                        
                        if done_base and not self.baseline_done:
                            self.baseline_done = True
                            self.baseline_finish_time = self.current_base_time
                            print(f"\n🏁 BASELINE FINISHED at t={self.baseline_finish_time:.1f}s")
                            print(f"⏳ Waiting for AI to finish...")
                            self.lbl_base_finish.config(
                                text=f"✅ Finished: {self.baseline_finish_time:.1f}s",
                                fg="green"
                            )
                
                # 🟢 AI step (chỉ chạy nếu chưa done)
                if not self.ai_done:
                    real_ai_env = self.env_ai.venv.envs[0] if hasattr(self.env_ai, 'venv') else self.env_ai.envs[0]
                    if not self.safe_switch_connection(real_ai_env):
                        print("❌ AI connection lost")
                        self.ai_done = True
                    else:
                        # 🚀 OPTIMIZATION: Batch predict để giảm overhead
                        action, _ = self.model.predict(self.obs_ai, deterministic=True)
                        self.obs_ai, _, done_ai, info_ai = self.env_ai.step(action)
                        self.current_ai_time = info_ai[0].get('simulation_time', 0)
                        
                        if done_ai[0] and not self.ai_done:  # VecEnv returns array
                            self.ai_done = True
                            self.ai_finish_time = self.current_ai_time
                            print(f"\n🏁 AI FINISHED at t={self.ai_finish_time:.1f}s")
                            if self.baseline_done:
                                print(f"✅ Both finished! Announcing winner...")
                            else:
                                print(f"⏳ Waiting for Baseline to finish...")
                            self.lbl_ai_finish.config(
                                text=f"✅ Finished: {self.ai_finish_time:.1f}s",
                                fg="green"
                            )
                
                # 🚀 Update UI periodically
                if step_idx % 3 == 0 or step_idx == steps - 1:
                    self.update_ui_metrics()
            
            # 🏆 Check if both done AFTER the batch loop
            if self.baseline_done and self.ai_done:
                self.announce_winner()
                # Đợi 3 giây để xem kết quả rồi mới stop
                self.root.after(3000, self.stop_dual_sim)
                return

            # Schedule next step
            self.root.after(real_delay, self.run_step)

        except Exception as e:
            print(f"❌ Error in run_step: {e}")
            import traceback
            traceback.print_exc()
            self.stop_dual_sim()

    def announce_winner(self):
        """🏆 Thông báo kết quả cuối cùng"""
        if self.baseline_finish_time is None or self.ai_finish_time is None:
            return
        
        time_diff = abs(self.ai_finish_time - self.baseline_finish_time)
        
        if self.ai_finish_time < self.baseline_finish_time:
            winner_text = f"🏆 AI WINS! (Faster by {time_diff:.1f}s)"
            winner_color = "green"
        elif self.ai_finish_time > self.baseline_finish_time:
            winner_text = f"🏆 BASELINE WINS! (Faster by {time_diff:.1f}s)"
            winner_color = "red"
        else:
            winner_text = "🤝 TIE!"
            winner_color = "blue"
        
        self.lbl_winner.config(text=winner_text, fg=winner_color)
        
        # Print summary
        print("\n" + "="*60)
        print("🏁 FINAL RESULTS")
        print("="*60)
        print(f"  Baseline: {self.baseline_finish_time:.1f}s")
        print(f"  AI Agent: {self.ai_finish_time:.1f}s")
        print(f"  {winner_text}")
        print("="*60 + "\n")

    def update_ui_metrics(self):
        """🚀 Tách riêng UI update để tối ưu"""
        def get_metrics(env_wrapper):
            real_env = None
            if hasattr(env_wrapper, 'venv'):
                real_env = env_wrapper.venv.envs[0]
            elif hasattr(env_wrapper, 'envs'):
                real_env = env_wrapper.envs[0]
            else:
                real_env = env_wrapper

            try:
                if hasattr(real_env, 'label'):
                    if not self.safe_switch_connection(real_env):
                        return 0.0, 0, 0
            except:
                return 0.0, 0, 0

            if not hasattr(real_env, 'vehicle_detail') or not real_env.vehicle_detail:
                return 0.0, 0, 0
            
            branch_metrics = real_env.vehicle_detail[0]
            
            total_wait = sum(b['waiting_time'] for b in branch_metrics)
            total_halt = sum(b['halting'] for b in branch_metrics)
            
            return total_wait, total_halt, real_env.current_phase_index

        # Get metrics (only if not done)
        if not self.baseline_done:
            base_wait, base_halt, base_phase = get_metrics(self.env_base)
            
            # Simulation time color
            sim_color = "blue"
            if self.ai_done:  # AI đã xong
                sim_color = "red"  # Baseline chậm hơn
            elif not self.ai_done and self.current_ai_time > 0:
                sim_color = "green" if self.current_base_time < self.current_ai_time else "red"
            
            self.lbl_base_sim_time.config(text=f"Sim Time: {self.current_base_time:.1f}s", fg=sim_color)
            self.lbl_base_wait.config(text=f"Wait: {base_wait:.1f}s")
            self.lbl_base_queue.config(text=f"Halt: {base_halt} vehs")
            self.lbl_base_phase.config(text=f"Phase: {base_phase}")
        
        if not self.ai_done:
            ai_wait, ai_halt, ai_phase = get_metrics(self.env_ai)
            
            # Simulation time color
            sim_color = "blue"
            if self.baseline_done:  # Baseline đã xong
                sim_color = "red"  # AI chậm hơn
            elif not self.baseline_done and self.current_base_time > 0:
                sim_color = "green" if self.current_ai_time < self.current_base_time else "red"
            
            # Metrics colors (so với baseline)
            wait_color = "green" if ai_wait < base_wait else "red"
            halt_color = "green" if ai_halt < base_halt else "red"
            
            self.lbl_ai_sim_time.config(text=f"Sim Time: {self.current_ai_time:.1f}s", fg=sim_color)
            self.lbl_ai_wait.config(text=f"Wait: {ai_wait:.1f}s", fg=wait_color)
            self.lbl_ai_queue.config(text=f"Halt: {ai_halt} vehs", fg=halt_color)
            self.lbl_ai_phase.config(text=f"Phase: {ai_phase}")

    def stop_dual_sim(self):
        """Stop simulation và cleanup"""
        print("\n🛑 Stopping simulation...")
        self.is_running = False
        
        # Close baseline
        if self.env_base:
            try:
                print(f"Closing baseline env ({getattr(self.env_base, 'label', 'unknown')})...")
                self.env_base.close()
            except Exception as e:
                print(f"⚠️ Error closing baseline: {e}")
            self.env_base = None
        
        # Close AI
        if self.env_ai:
            try:
                real_ai_env = self.env_ai.venv.envs[0] if hasattr(self.env_ai, 'venv') else self.env_ai.envs[0]
                print(f"Closing AI env ({getattr(real_ai_env, 'label', 'unknown')})...")
                self.env_ai.close()
            except Exception as e:
                print(f"⚠️ Error closing AI: {e}")
            self.env_ai = None
        
        # Force close all TraCI
        try:
            traci.close(False)
        except:
            pass
        
        self.btn_start.config(state="normal")
        self.lbl_status.config(text="Stopped")
        print("✅ Cleanup complete\n")

if __name__ == "__main__":
    if 'SUMO_HOME' in os.environ:
        tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
        sys.path.append(tools)
    else:
        sys.path.append(r"C:\Program Files (x86)\Eclipse\Sumo\tools")

    root = tk.Tk()
    app = DualSumoDashboard(root)
    root.mainloop()