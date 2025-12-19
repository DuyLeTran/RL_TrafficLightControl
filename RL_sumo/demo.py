import tkinter as tk
from tkinter import ttk, filedialog
import os
import sys
import numpy as np
from pathlib import Path
from stable_baselines3 import PPO, A2C, DQN, TD3
import time
import multiprocessing as mp
from multiprocessing import Process
import queue

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from datetime import datetime

from utils.env import SumoEnv
from utils.sumo_env_td3 import SumoTrafficEnvTD3
from demo_config import CLASSIC_CONFIG, TD3_CONFIG, LOG_DIR
from utils.wrapper import NormalizeWrapper, FrameStackWrapper


def model_worker(config, algo_name, model_path, vec_stats_path, frame_stack, base_obs_size,
                 result_queue, command_queue, stop_event, start_event, port_seed,
                 is_baseline=False, env_type="CLASSIC", use_gui=True, route_file=None):
    """Worker function với base_obs_size và route_file được truyền vào"""
    try:
        if env_type == "TD3":
            env = SumoTrafficEnvTD3(
                sumocfg_path=config["sumocfg"], tls_id=config["tls_id"],
                gui=use_gui, is_test=True, base_line_test=is_baseline,
                port_seed=port_seed, algo_name=f"{'Baseline' if is_baseline else algo_name}",
                is_evaluate=True, log_each_step=False,
            )
        else:
            env = SumoEnv(
                sumocfg_path=config["sumocfg"], tls_id=config["tls_id"],
                gui=use_gui, is_test=True, base_line_test=is_baseline,
                port_seed=port_seed, algo_name=f"{'Baseline' if is_baseline else algo_name}",
                is_evaluate=True, log_each_step=False,
                route_dir=route_file
            )
        
        model = None
        if not is_baseline and model_path:
            if env_type == "TD3":
                model = TD3.load(model_path)
            else:
                normalize_wrapper = None
                if vec_stats_path:
                    normalize_wrapper = NormalizeWrapper(env, vec_stats_path, frame_stack=frame_stack)
                    env = normalize_wrapper
                if frame_stack > 1:
                    env = FrameStackWrapper(env, n_stack=frame_stack, normalize_wrapper=normalize_wrapper)
                
                algo_map = {"PPO": PPO, "A2C": A2C, "DQN": DQN}
                model = algo_map[algo_name].load(model_path)
        
        obs, info = env.reset()
        worker_name = "Baseline" if is_baseline else algo_name
        
        if not is_baseline and model is not None:
            expected_shape = model.observation_space.shape
            actual_shape = obs.shape
            print(f"[{worker_name}] Obs shape: expected={expected_shape}, actual={actual_shape}")
            if expected_shape != actual_shape: 
                raise ValueError(f"Shape mismatch! Model expects {expected_shape}, got {actual_shape}")
        
        result_queue.put({'type': 'ready', 'worker': worker_name})
        
        start_event.wait()
        
        time_history, total_wait_history, max_wait_history = [], [], []
        halt_history, avg_wait_history = [], []
        max_total_wait, max_wait, max_halt = 0.0, 0.0, 0
        
        while not stop_event.is_set():
            try:
                cmd = command_queue.get_nowait()
                if cmd == 'stop':
                    break
            except queue.Empty:
                pass
            
            if is_baseline:
                action = np.array([0.0]) if env_type == "TD3" else 0
            else:
                action, _ = model.predict(obs, deterministic=True)
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            sim_time = info.get('simulation_time', 0)
            total_wait = info.get('total_waiting_time', 0.0)
            mwait = info.get('max_waiting_time', 0.0)
            halt = info.get('total_halting', 0)
            avg_wait = info.get('avg_waiting_time', 0)
            
            time_history.append(sim_time)
            total_wait_history.append(total_wait)
            max_wait_history.append(mwait)
            halt_history.append(halt)
            avg_wait_history.append(avg_wait)
            
            max_total_wait = max(max_total_wait, total_wait)
            max_wait = max(max_wait, mwait)
            max_halt = max(max_halt, halt)
            
            # ✅ CHỈ LẤY PHASE STATS CHO AI MODEL
            phase_stats = {}
            if not is_baseline:
                phase_stats = info.get('phase_stats', {})

            result_queue.put({
                'type': 'step', 
                'worker': worker_name,
                'sim_time': sim_time, 
                'total_wait': total_wait,
                'max_wait': mwait, 
                'halt': halt,
                'max_total_wait': max_total_wait, 
                'max_max_wait': max_wait, 
                'max_halt': max_halt,
                'phase_stats': phase_stats
            })

            if done:
                # ✅ CHỈ LẤY PHASE STATS CHO AI MODEL
                final_phase_stats = {}
                if not is_baseline:
                    final_phase_stats = info.get('phase_stats', {})
                
                result_queue.put({
                    'type': 'finished', 
                    'worker': worker_name,
                    'finish_time': sim_time, 
                    'max_total_wait': max_total_wait,
                    'max_wait': max_wait, 
                    'max_halt': max_halt,
                    'phase_stats': final_phase_stats,
                    'history': {
                        'time': time_history, 
                        'total_wait': total_wait_history,
                        'max_wait': max_wait_history, 
                        'halt': halt_history, 
                        'avg_wait': avg_wait_history
                    }
                })
                break
            time.sleep(0.001)
        
        env.close()
    except Exception as e:
        import traceback
        traceback.print_exc()
        result_queue.put({'type': 'error', 'worker': algo_name if not is_baseline else 'Baseline', 'error': str(e)})


class ChartGenerator:
    def __init__(self, output_dir="charts"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.colors = {
            'Baseline': ('blue', '--', 2.0), 
            'DQN': ('red', '-', 1.5),
            'PPO': ('green', '-', 1.5), 
            'A2C': ('orange', '-', 1.5), 
            'TD3': ('purple', '-', 1.5),
        }
    
    def generate_single_run(self, history, name):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        color = self.colors.get(name, ('gray', '-', 1.5))
        fig.suptitle(f'{name} - Single Run', fontsize=12, fontweight='bold')
        
        metrics = [
            ('avg_wait', 'Avg Wait', axes[0, 0]), 
            ('total_wait', 'Total Wait', axes[0, 1]),
            ('halt', 'Halting', axes[1, 0]), 
            ('max_wait', 'Max Wait', axes[1, 1])
        ]
        
        for key, title, ax in metrics: 
            ax.plot(history['time'], history[key], color=color[0], linestyle=color[1], lw=color[2])
            ax.set_title(title, fontsize=10)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / f"run_{name}_{datetime.now().strftime('%H%M%S')}.png"
        plt.savefig(save_path, dpi=150)
        return fig, save_path
    
    def generate_single_comparison(self, baseline_history, ai_history, ai_name):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f'{ai_name} vs Baseline', fontsize=12, fontweight='bold')
        
        metrics = [
            ('avg_wait', 'Avg Wait', axes[0, 0]), 
            ('total_wait', 'Total Wait', axes[0, 1]),
            ('halt', 'Halting', axes[1, 0]), 
            ('max_wait', 'Max Wait', axes[1, 1])
        ]
        
        for key, title, ax in metrics:
            ax.plot(baseline_history['time'], baseline_history[key], 'b--', label='Baseline', lw=1.5)
            ax.plot(ai_history['time'], ai_history[key], 'r-', label=ai_name, lw=1.5)
            ax.set_title(title, fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / f"cmp_{ai_name}_{datetime.now().strftime('%H%M%S')}.png"
        plt.savefig(save_path, dpi=150)
        return fig, save_path
    
    def generate_multi_comparison(self, all_histories):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Multi-Model Comparison', fontsize=12, fontweight='bold')
        
        metrics = [
            ('avg_wait', 'Avg Wait', axes[0, 0]), 
            ('total_wait', 'Total Wait', axes[0, 1]),
            ('halt', 'Halting', axes[1, 0]), 
            ('max_wait', 'Max Wait', axes[1, 1])
        ]
        
        for key, title, ax in metrics:
            for name, history in all_histories.items():
                color, ls, lw = self.colors.get(name, ('gray', '-', 1.0))
                ax.plot(history['time'], history[key], color=color, linestyle=ls, label=name, lw=lw)
            ax.set_title(title, fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / f"multi_{datetime.now().strftime('%H%M%S')}.png"
        plt.savefig(save_path, dpi=150)
        return fig, save_path
    
    def generate_summary_bars(self, all_results):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        names = list(all_results.keys())
        x = np.arange(len(names))
        colors = [self.colors.get(n, ('gray',))[0] for n in names]
        
        metrics = [
            ('max_total_wait', 'Max Total Wait'),
            ('max_wait', 'Max Wait'), 
            ('max_halt', 'Max Halt')
        ]
        
        for (key, title), ax in zip(metrics, axes):
            values = [all_results[n].get(key, 0) for n in names]
            ax.bar(x, values, color=colors, alpha=0.7)
            ax.set_title(title, fontsize=10)
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
        
        plt.tight_layout()
        save_path = self.output_dir / f"summary_{datetime.now().strftime('%H%M%S')}.png"
        plt.savefig(save_path, dpi=150)
        return fig, save_path

    def generate_phase_comparison(self, phase_stats_dict):
        """Generate comprehensive phase duration comparison"""
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        workers = list(phase_stats_dict.keys())
        phase_names = ["Pha Chính", "Pha Phụ", "Pha Rẽ Trái"]
        colors_phase = ['green', 'orange', 'purple']
        colors_worker = {
            'Baseline': ('blue', '--'), 
            'DQN': ('red', '-'), 
            'PPO': ('green', '-'), 
            'A2C': ('orange', '-'),
            'TD3': ('purple', '-')
        }
        
        # Row 1: Average durations per phase
        for col, (phase_name, phase_color) in enumerate(zip(phase_names, colors_phase)):
            ax = fig.add_subplot(gs[0, col])
            
            worker_names = []
            avg_vals = []
            bar_colors = []
            
            for worker in workers:
                stats = phase_stats_dict[worker][col]
                if stats['count'] > 0:
                    worker_names.append(worker)
                    avg_vals.append(stats['avg'])
                    bar_colors.append(colors_worker.get(worker, ('gray', '-'))[0])
            
            bars = ax.bar(range(len(worker_names)), avg_vals, color=bar_colors, alpha=0.7)
            ax.set_title(f'{phase_name}', fontweight='bold')
            ax.set_ylabel('Avg Duration (s)')
            ax.set_xticks(range(len(worker_names)))
            ax.set_xticklabels(worker_names, rotation=45, ha='right')
            ax.grid(True, alpha=0.3, axis='y')
            ax.axhline(y=20, color='g', linestyle='--', alpha=0.3)
            ax.axhline(y=40, color='r', linestyle='--', alpha=0.3)
            
            for bar, val in zip(bars, avg_vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                       f'{val:.1f}s', ha='center', va='bottom', fontsize=9)
        
        # Row 2: Min/Max/Avg comparison per worker
        for col, worker in enumerate(workers):
            if col >= 3:
                break
            ax = fig.add_subplot(gs[1, col])
            
            phases_x = np.arange(3)
            width = 0.25
            
            mins = [phase_stats_dict[worker][i]['min'] for i in range(3)]
            avgs = [phase_stats_dict[worker][i]['avg'] for i in range(3)]
            maxs = [phase_stats_dict[worker][i]['max'] for i in range(3)]
            
            ax.bar(phases_x - width, mins, width, label='Min', alpha=0.7, color='lightblue')
            ax.bar(phases_x, avgs, width, label='Avg', alpha=0.7, color='blue')
            ax.bar(phases_x + width, maxs, width, label='Max', alpha=0.7, color='darkblue')
            
            ax.set_title(f'{worker} - Range', fontweight='bold')
            ax.set_ylabel('Duration (s)')
            ax.set_xticks(phases_x)
            ax.set_xticklabels(phase_names, rotation=45, ha='right')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3, axis='y')
        
        # Row 3: History trends
        for col in range(3):
            ax = fig.add_subplot(gs[2, col])
            
            for worker in workers:
                stats = phase_stats_dict[worker][col]
                history = stats.get('history', [])
                
                if len(history) > 0:
                    color, ls = colors_worker.get(worker, ('gray', '-'))
                    ax.plot(range(len(history)), history, 
                           color=color, linestyle=ls, marker='o', 
                           markersize=4, label=worker, alpha=0.7)
            
            ax.set_title(f'{phase_names[col]} - History', fontweight='bold')
            ax.set_xlabel('Cycle')
            ax.set_ylabel('Duration (s)')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.axhline(y=20, color='g', linestyle=':', alpha=0.3)
            ax.axhline(y=40, color='r', linestyle=':', alpha=0.3)
        
        fig.suptitle('Phase Duration Comprehensive Analysis', 
                    fontsize=14, fontweight='bold', y=0.995)
        
        save_path = self.output_dir / f"phase_analysis_{datetime.now().strftime('%H%M%S')}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig, save_path


class FlexibleSumoDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("🚦 Traffic Control Dashboard")
        
        self.is_running = False
        self.processes = {}
        self.result_queue = None
        self.cmd_queues = {}
        self.stop_event = None
        self.start_event = None
        self.ready_workers = set()
        self.histories = {}
        self.results = {}
        self.model_cache = {}
        self.current_metrics = {}
        self.current_mode = 'single'
        self.current_algo = 'A2C'
        self.current_run_mode = 'both'
        self.expected_workers = set()
        self.phase_stats_data = {}
        
        # Settings variables
        self.use_custom_model = tk.BooleanVar(value=False)
        self.custom_model_folder = tk.StringVar(value="")
        self.custom_frame_stack = tk.IntVar(value=3)
        self.custom_base_obs = tk.IntVar(value=53)
        
        self.use_custom_route = tk.BooleanVar(value=False)
        self.custom_route_path = tk.StringVar(value="")
        
        self.auto_generate_chart = tk.BooleanVar(value=True)
        self.show_chart_popup = tk.BooleanVar(value=True)
        self.chart_output_dir = tk.StringVar(value="charts")
        
        self.chart_generator = ChartGenerator()
        
        self.root.geometry("700x750")
        self.root.resizable(True, True)
        
        self.create_ui()
        self.refresh_models()
    
    def create_ui(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Tab 1: Single Model
        self.tab_single = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_single, text="🎯 Single Model")
        self.create_single_tab()
        
        # Tab 2: Multi-Model
        self.tab_multi = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_multi, text="📊 Multi-Model")
        self.create_multi_tab()
        
        # Tab 3: Settings
        self.tab_settings = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_settings, text="⚙️ Settings")
        self.create_settings_tab()
        
        # Status bar
        self.lbl_status = tk.Label(self.root, text="Ready", bd=1, relief=tk.SUNKEN, anchor=tk.W, font=("Arial", 9))
        self.lbl_status.pack(side=tk.BOTTOM, fill=tk.X)
    
    def create_settings_tab(self):
        """Settings tab với scrollable frame"""
        canvas = tk.Canvas(self.tab_settings)
        scrollbar = ttk.Scrollbar(self.tab_settings, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Custom Model Section
        frame_model = tk.LabelFrame(scrollable_frame, text="🎯 Custom Model Weights", font=("Arial", 10, "bold"))
        frame_model.pack(fill="x", padx=10, pady=8)
        
        tk.Checkbutton(
            frame_model, text="Use custom model (override auto-detect)", 
            variable=self.use_custom_model, font=("Arial", 9),
            command=self.on_custom_model_toggle
        ).pack(anchor="w", padx=10, pady=5)
        
        folder_frame = tk.Frame(frame_model)
        folder_frame.pack(fill="x", padx=10, pady=3)
        
        tk.Label(folder_frame, text="Algorithm Folder:", 
                font=("Arial", 9), width=14, anchor="w").pack(side="left")
        
        self.entry_custom_folder = tk.Entry(folder_frame, 
                                            textvariable=self.custom_model_folder,
                                            font=("Arial", 9), 
                                            state="readonly", 
                                            readonlybackground="#f0f0f0")
        self.entry_custom_folder.pack(side="left", fill="x", expand=True, padx=5)
        
        self.btn_browse_folder = tk.Button(folder_frame, 
                                            text="📂 Browse", 
                                            command=self.browse_model_folder,
                                            state="disabled", 
                                            font=("Arial", 8))
        self.btn_browse_folder.pack(side="right")
        
        param_frame = tk.Frame(frame_model)
        param_frame.pack(fill="x", padx=10, pady=5)
        
        tk.Label(param_frame, text="Frame Stack:", font=("Arial", 9)).pack(side="left")
        self.spin_frame_stack = tk.Spinbox(param_frame, from_=1, to=10, 
                                           textvariable=self.custom_frame_stack,
                                           width=5, state="disabled", font=("Arial", 9))
        self.spin_frame_stack.pack(side="left", padx=5)
        
        tk.Label(param_frame, text="Base Obs:", font=("Arial", 9)).pack(side="left", padx=(20, 0))
        self.spin_base_obs = tk.Spinbox(param_frame, from_=1, to=200, 
                                        textvariable=self.custom_base_obs,
                                        width=5, state="disabled", font=("Arial", 9))
        self.spin_base_obs.pack(side="left", padx=5)
        
        self.btn_auto_detect = tk.Button(param_frame, text="🔍 Auto Detect", 
                                         command=self.auto_detect_from_model,
                                         state="disabled", font=("Arial", 8))
        self.btn_auto_detect.pack(side="right")
        
        tk.Button(frame_model, text="🗑️ Clear Model Settings", 
                 command=self.clear_model_settings,
                 font=("Arial", 8), fg="gray").pack(pady=5)
        
        # Custom Route Section
        frame_route = tk.LabelFrame(scrollable_frame, text="🛣️ Custom Route File", font=("Arial", 10, "bold"))
        frame_route.pack(fill="x", padx=10, pady=8)
        
        tk.Checkbutton(
            frame_route, text="Use custom route file (override default scenario)", 
            variable=self.use_custom_route, font=("Arial", 9),
            command=self.on_custom_route_toggle
        ).pack(anchor="w", padx=10, pady=5)
        
        route_frame = tk.Frame(frame_route)
        route_frame.pack(fill="x", padx=10, pady=3)
        
        tk.Label(route_frame, text="Route (.rou.xml):", 
                font=("Arial", 9), width=14, anchor="w").pack(side="left")
        
        self.entry_custom_route = tk.Entry(route_frame, 
                                           textvariable=self.custom_route_path,
                                           font=("Arial", 9), 
                                           state="readonly", 
                                           readonlybackground="#f0f0f0")
        self.entry_custom_route.pack(side="left", fill="x", expand=True, padx=5)
        
        self.btn_browse_route = tk.Button(route_frame, text="📂 Browse", 
                                          command=self.browse_custom_route,
                                          state="disabled", font=("Arial", 8))
        self.btn_browse_route.pack(side="right")
        
        tk.Label(frame_route, text="💡 If not set, uses default scenario from env_config.json",
                 font=("Arial", 8), fg="gray").pack(anchor="w", padx=10, pady=3)
        
        tk.Button(frame_route, text="🗑️ Clear Route Settings", 
                 command=self.clear_route_settings,
                 font=("Arial", 8), fg="gray").pack(pady=5)
        
        # Chart Settings
        frame_chart = tk.LabelFrame(scrollable_frame, text="📈 Chart Settings", font=("Arial", 10, "bold"))
        frame_chart.pack(fill="x", padx=10, pady=8)
        
        tk.Checkbutton(frame_chart, text="Auto-generate charts after simulation",
                       variable=self.auto_generate_chart, font=("Arial", 9)).pack(anchor="w", padx=10, pady=3)
        
        tk.Checkbutton(frame_chart, text="Show chart popup window",
                       variable=self.show_chart_popup, font=("Arial", 9)).pack(anchor="w", padx=10, pady=3)
        
        dir_frame = tk.Frame(frame_chart)
        dir_frame.pack(fill="x", padx=10, pady=5)
        
        tk.Label(dir_frame, text="Output Dir:", 
                font=("Arial", 9), width=14, anchor="w").pack(side="left")
        tk.Entry(dir_frame, textvariable=self.chart_output_dir, 
                font=("Arial", 9), width=20).pack(side="left", padx=5)
        tk.Button(dir_frame, text="📂", command=self.browse_chart_dir, 
                 font=("Arial", 8)).pack(side="left")
        
        # Settings Summary
        frame_summary = tk.LabelFrame(scrollable_frame, text="📋 Current Settings Summary", 
                                     font=("Arial", 10, "bold"))
        frame_summary.pack(fill="x", padx=10, pady=8)
        
        self.lbl_settings_summary = tk.Label(frame_summary, text="", 
                                             font=("Arial", 9), fg="gray", 
                                             justify="left", anchor="w")
        self.lbl_settings_summary.pack(fill="x", padx=10, pady=10)
        
        self.update_settings_summary()
        
        # Quick Actions
        frame_actions = tk.LabelFrame(scrollable_frame, text="⚡ Quick Actions", font=("Arial", 10, "bold"))
        frame_actions.pack(fill="x", padx=10, pady=8)
        
        btn_row = tk.Frame(frame_actions)
        btn_row.pack(fill="x", padx=10, pady=10)
        
        tk.Button(btn_row, text="🔄 Refresh Models", command=self.refresh_models,
                  bg="#17a2b8", fg="white", font=("Arial", 9, "bold")).pack(side="left", padx=5)
        
        tk.Button(btn_row, text="🗑️ Reset All Settings", command=self.reset_all_settings,
                  bg="#6c757d", fg="white", font=("Arial", 9, "bold")).pack(side="left", padx=5)
        
        tk.Button(btn_row, text="📂 Open Charts Folder", command=self.open_charts_folder,
                  font=("Arial", 9)).pack(side="right", padx=5)
    
    def on_custom_model_toggle(self):
        """Toggle custom model settings"""
        if self.use_custom_model.get():
            self.entry_custom_folder.config(state="normal", bg="white")
            self.btn_browse_folder.config(state="normal")
            self.spin_frame_stack.config(state="normal")
            self.spin_base_obs.config(state="normal")
            self.btn_auto_detect.config(state="normal")
        else:
            self.entry_custom_folder.config(state="readonly", readonlybackground="#f0f0f0")
            self.btn_browse_folder.config(state="disabled")
            self.spin_frame_stack.config(state="disabled")
            self.spin_base_obs.config(state="disabled")
            self.btn_auto_detect.config(state="disabled")
        self.update_settings_summary()
    
    def on_custom_route_toggle(self):
        """Toggle custom route settings"""
        if self.use_custom_route.get():
            self.entry_custom_route.config(state="normal", bg="white")
            self.btn_browse_route.config(state="normal")
        else:
            self.entry_custom_route.config(state="readonly", readonlybackground="#f0f0f0")
            self.btn_browse_route.config(state="disabled")
        self.update_settings_summary()
    
    def browse_model_folder(self):
        """Browse for algorithm folder"""
        dirpath = filedialog.askdirectory(
            title="Select Algorithm Folder (e.g., logs/A2C/)",
            initialdir="logs/"
        )
        
        if dirpath:
            self.custom_model_folder.set(dirpath)
            folder_name = Path(dirpath).name
            
            if folder_name in ["PPO", "A2C", "DQN", "TD3"]:
                self.lbl_status.config(text=f"✅ Selected: {folder_name} folder")
            else:
                self.lbl_status.config(text=f"⚠️ Folder name should be PPO/A2C/DQN/TD3")
            
            self.update_settings_summary()
    
    def browse_custom_route(self):
        """Browse for route file"""
        filepath = filedialog.askopenfilename(
            title="Select Route File",
            filetypes=[("Route XML files", "*.rou.xml"), ("XML files", "*.xml"), ("All files", "*.*")]
        )
        if filepath:
            self.custom_route_path.set(filepath)
            self.update_settings_summary()
            self.lbl_status.config(text=f"✅ Route: {Path(filepath).name}")
    
    def browse_chart_dir(self):
        """Browse for chart output directory"""
        dirpath = filedialog.askdirectory(title="Select Chart Output Directory")
        if dirpath:
            self.chart_output_dir.set(dirpath)
            self.chart_generator.output_dir = Path(dirpath)
            self.update_settings_summary()
    
    def auto_detect_from_model(self):
        """Auto-detect frame_stack and base_obs from selected folder"""
        folder_path = self.custom_model_folder.get()
        if not folder_path or not os.path.exists(folder_path):
            self.lbl_status.config(text="⚠️ Please select a valid folder first")
            return
        
        checkpoint_dir = Path(folder_path) / "callbacks" / "checkpoints"
        if not checkpoint_dir.exists():
            self.lbl_status.config(text="⚠️ No checkpoints folder found")
            return
        
        checkpoints = list(checkpoint_dir.glob("*.zip"))
        if not checkpoints:
            self.lbl_status.config(text="⚠️ No checkpoint files found")
            return
        
        model_path = str(max(checkpoints, key=lambda f: f.stat().st_mtime))
        folder_name = Path(folder_path).name
        
        frame_stack, base_obs_size = self._detect_frame_stack(folder_name, model_path)
        
        self.custom_frame_stack.set(frame_stack)
        self.custom_base_obs.set(base_obs_size)
        
        self.lbl_status.config(text=f"✅ Detected: frame_stack={frame_stack}, base_obs={base_obs_size}")
        self.update_settings_summary()
    
    def clear_model_settings(self):
        """Clear all model settings"""
        self.use_custom_model.set(False)
        self.custom_model_folder.set("")
        self.custom_frame_stack.set(3)
        self.custom_base_obs.set(53)
        self.on_custom_model_toggle()
        self.lbl_status.config(text="🗑️ Model settings cleared")
        self.update_settings_summary()
    
    def clear_route_settings(self):
        """Clear route settings"""
        self.use_custom_route.set(False)
        self.custom_route_path.set("")
        self.on_custom_route_toggle()
        self.lbl_status.config(text="🗑️ Route settings cleared")
        self.update_settings_summary()
    
    def reset_all_settings(self):
        """Reset all settings to default"""
        self.clear_model_settings()
        self.clear_route_settings()
        self.auto_generate_chart.set(True)
        self.show_chart_popup.set(True)
        self.chart_output_dir.set("charts")
        self.chart_generator.output_dir = Path("charts")
        self.update_settings_summary()
        self.lbl_status.config(text="🔄 All settings reset to default")
    
    def open_charts_folder(self):
        """Open charts folder in file explorer"""
        chart_dir = Path(self.chart_output_dir.get())
        chart_dir.mkdir(exist_ok=True)
        
        if sys.platform == 'win32':
            os.startfile(chart_dir)
        elif sys.platform == 'darwin':
            os.system(f'open "{chart_dir}"')
        else:
            os.system(f'xdg-open "{chart_dir}"')
    
    def update_settings_summary(self):
        """Update settings summary display"""
        lines = []
        
        # Model settings
        if self.use_custom_model.get():
            folder_path = self.custom_model_folder.get()
            
            if folder_path:
                folder_name = Path(folder_path).name
                checkpoint_dir = Path(folder_path) / "callbacks" / "checkpoints"
                has_checkpoint = checkpoint_dir.exists() and len(list(checkpoint_dir.glob("*.zip"))) > 0
                
                vecnorm_dir = Path(folder_path) / "callbacks" / "vecnormalize_stats"
                has_vecnorm = vecnorm_dir.exists() and len(list(vecnorm_dir.glob("*.pkl"))) > 0
                
                lines.append(f"📦 Custom Folder: {folder_name}/")
                lines.append(f"   Checkpoint: {'✓' if has_checkpoint else '✗'}")
                lines.append(f"   VecNorm: {'✓' if has_vecnorm else '✗'}")
                lines.append(f"   Frame Stack: {self.custom_frame_stack.get()}")
                lines.append(f"   Base Obs: {self.custom_base_obs.get()}")
            else:
                lines.append("📦 Custom Folder: (Not set)")
        else:
            lines.append("📦 Model: Auto-detect from logs/")
        
        lines.append("")
        
        # Route settings
        if self.use_custom_route.get():
            route_name = Path(self.custom_route_path.get()).name if self.custom_route_path.get() else "(Not set)"
            lines.append(f"🛣️ Custom Route: {route_name}")
        else:
            lines.append("🛣️ Route: Default from scenario config")
        
        lines.append("")
        
        # Chart settings
        lines.append(f"📈 Auto Chart: {'Yes' if self.auto_generate_chart.get() else 'No'}")
        lines.append(f"🖼️ Show Popup: {'Yes' if self.show_chart_popup.get() else 'No'}")
        lines.append(f"📁 Output: {self.chart_output_dir.get()}/")
        
        self.lbl_settings_summary.config(text="\n".join(lines))
    
    def get_model_settings(self, algo_name):
        """Get model settings - auto find checkpoint/vecnorm in folder"""
        if self.use_custom_model.get():
            folder_path = self.custom_model_folder.get()
            
            if not folder_path or not os.path.exists(folder_path):
                return None, None, 1, 65
            
            # Auto find checkpoint
            checkpoint_dir = Path(folder_path) / "callbacks" / "checkpoints"
            model_path = None
            
            if checkpoint_dir.exists():
                checkpoints = list(checkpoint_dir.glob("*.zip"))
                if checkpoints:
                    model_path = str(max(checkpoints, key=lambda f: f.stat().st_mtime))
            
            # Auto find vecnorm
            vecnorm_dir = Path(folder_path) / "callbacks" / "vecnormalize_stats"
            vec_path = None
            
            if vecnorm_dir.exists():
                vec_files = list(vecnorm_dir.glob("*.pkl"))
                if vec_files:
                    vec_path = str(max(vec_files, key=lambda f: f.stat().st_mtime))
            
            # ✅ TỰ ĐỘNG DETECT từ model nếu chưa set
            frame_stack = self.custom_frame_stack.get()
            base_obs_size = self.custom_base_obs.get()
            
            # Nếu đang là giá trị mặc định, auto-detect lại
            if model_path and (frame_stack == 3 and base_obs_size == 53):
                detected_fs, detected_obs = self._detect_frame_stack(
                    Path(folder_path).name, model_path)
                
                # Update UI values
                self.custom_frame_stack.set(detected_fs)
                self.custom_base_obs.set(detected_obs)
                
                frame_stack = detected_fs
                base_obs_size = detected_obs
                
                print(f"🔍 Auto-detected: frame_stack={frame_stack}, base_obs={base_obs_size}")
            
            return model_path, vec_path, frame_stack, base_obs_size
        else:
            # Auto-detect from cache
            if algo_name in self.model_cache:
                info = self.model_cache[algo_name]
                return (info['model_path'], info['vec_path'], 
                       info['frame_stack'], info['base_obs_size'])
            return None, None, 1, 65
    
    def get_route_file(self):
        """Get route file path or None"""

        if self.use_custom_route.get():
            route_path = self.custom_route_path.get()
            if route_path and os.path.exists(route_path):
                return route_path
        return None
    
    def create_single_tab(self):
        top_frame = tk.Frame(self.tab_single)
        top_frame.pack(fill="x", padx=10, pady=5)
        
        tk.Label(top_frame, text="Env:", font=("Arial", 9, "bold")).pack(side="left")
        self.single_env_var = tk.StringVar(value="CLASSIC")
        env_combo = ttk.Combobox(top_frame, textvariable=self.single_env_var,
                                 values=["CLASSIC", "TD3"], width=8, state="readonly")
        env_combo.pack(side="left", padx=5)
        env_combo.bind("<<ComboboxSelected>>", lambda e: self.on_single_env_change())
        
        tk.Label(top_frame, text="Algo:", font=("Arial", 9, "bold")).pack(side="left", padx=(15, 0))
        self.single_algo_var = tk.StringVar(value="A2C")
        self.algo_combo = ttk.Combobox(top_frame, textvariable=self.single_algo_var,
                                       values=["PPO", "A2C", "DQN"], width=6, state="readonly")
        self.algo_combo.pack(side="left", padx=5)
        
        self.btn_refresh_single = tk.Button(top_frame, text="🔄", command=self.refresh_models,
                                           font=("Arial", 9), bg="#17a2b8", fg="white")
        self.btn_refresh_single.pack(side="right", padx=2)
        
        tk.Button(top_frame, text="⚙️", command=lambda: self.notebook.select(2),
                 font=("Arial", 9)).pack(side="right", padx=2)
        
        self.model_info_label = tk.Label(self.tab_single, text="", font=("Arial", 8), fg="gray")
        self.model_info_label.pack(fill="x", padx=10)
        
        self.settings_indicator = tk.Label(self.tab_single, text="", font=("Arial", 8), fg="blue")
        self.settings_indicator.pack(fill="x", padx=10)
        
        # Run Mode Frame
        frame_run_mode = tk.LabelFrame(self.tab_single, text="🎮 Run Mode", font=("Arial", 9, "bold"))
        frame_run_mode.pack(fill="x", padx=10, pady=5)
        
        self.single_run_mode_var = tk.StringVar(value="both")
        mode_inner = tk.Frame(frame_run_mode)
        mode_inner.pack(pady=3)
        
        for text, val in [("⚡ Both", "both"), ("🛑 Baseline", "baseline"), ("🤖 AI Only", "ai")]:
            tk.Radiobutton(mode_inner, text=text, variable=self.single_run_mode_var, value=val,
                          font=("Arial", 9), command=self.on_run_mode_change).pack(side="left", padx=10)
        
        self.run_mode_info = tk.Label(frame_run_mode, text="Chạy cả Baseline và AI", 
                                      font=("Arial", 8), fg="gray")
        self.run_mode_info.pack()
        
        # GUI Options
        frame_gui = tk.LabelFrame(self.tab_single, text="🖥️ GUI Options", font=("Arial", 9, "bold"))
        frame_gui.pack(fill="x", padx=10, pady=5)
        
        gui_inner = tk.Frame(frame_gui)
        gui_inner.pack(pady=3)
        
        self.single_baseline_gui_var = tk.BooleanVar(value=True)
        self.single_ai_gui_var = tk.BooleanVar(value=True)
        
        self.single_baseline_gui_cb = tk.Checkbutton(gui_inner, text="🛑 Baseline GUI",
                                                     variable=self.single_baseline_gui_var, 
                                                     font=("Arial", 9))
        self.single_baseline_gui_cb.pack(side="left", padx=15)
        
        self.single_ai_gui_cb = tk.Checkbutton(gui_inner, text="🤖 AI GUI",
                                               variable=self.single_ai_gui_var, 
                                               font=("Arial", 9))
        self.single_ai_gui_cb.pack(side="left", padx=15)
        
        # Metrics Display
        frame_metrics = tk.Frame(self.tab_single)
        frame_metrics.pack(fill="both", expand=True, padx=10, pady=5)
        
        self.frame_single_base = tk.LabelFrame(frame_metrics, text="🛑 BASELINE", 
                                               fg="blue", font=("Arial", 9, "bold"))
        self.frame_single_base.pack(side="left", fill="both", expand=True, padx=3)
        
        self.single_base_labels = {}
        for key in ["Sim Time", "Total Wait", "Max Wait", "Halting"]:
            lbl = tk.Label(self.frame_single_base, text=f"{key}: --", 
                          font=("Arial", 9), fg="gray")
            lbl.pack(pady=2)
            self.single_base_labels[key] = lbl
        
        self.single_base_status = tk.Label(self.frame_single_base, text="Ready", 
                                          font=("Arial", 8, "bold"), fg="gray")
        self.single_base_status.pack(pady=3)
        
        self.frame_single_ai = tk.LabelFrame(frame_metrics, text="🤖 AI MODEL", 
                                            fg="red", font=("Arial", 9, "bold"))
        self.frame_single_ai.pack(side="right", fill="both", expand=True, padx=3)
        
        self.single_ai_labels = {}
        for key in ["Sim Time", "Total Wait", "Max Wait", "Halting"]:
            lbl = tk.Label(self.frame_single_ai, text=f"{key}: --", 
                          font=("Arial", 9), fg="gray")
            lbl.pack(pady=2)
            self.single_ai_labels[key] = lbl
        
        self.single_ai_status = tk.Label(self.frame_single_ai, text="Ready", 
                                        font=("Arial", 8, "bold"), fg="gray")
        self.single_ai_status.pack(pady=3)
        
        self.single_winner = tk.Label(self.tab_single, text="", font=("Arial", 11, "bold"))
        self.single_winner.pack(pady=3)
        
        frame_phase_stats = tk.LabelFrame(self.tab_single, text="🚦 Phase Duration Stats", 
                                         font=("Arial", 9, "bold"))
        frame_phase_stats.pack(fill="x", padx=10, pady=5)
        
        # ✅ THÊM NOTE
        note_label = tk.Label(frame_phase_stats, 
                             text="📌 Note: Phase stats only available for AI Model", 
                             font=("Arial", 7, "italic"), 
                             fg="gray")
        note_label.pack(anchor="w", padx=5, pady=(0, 3))

        self.phase_stat_labels = {}
        phase_names = ["Pha Chính", "Pha Phụ", "Pha Rẽ Trái"]
        colors = ["green", "orange", "purple"]

        for idx, (name, color) in enumerate(zip(phase_names, colors)):
            phase_frame = tk.Frame(frame_phase_stats)
            phase_frame.pack(fill="x", padx=5, pady=2)
            
            tk.Label(phase_frame, text=f"🔴 {name}:", font=("Arial", 8, "bold"), 
                    fg=color, width=12, anchor="w").pack(side="left")
            
            stats_container = tk.Frame(phase_frame)
            stats_container.pack(side="left", fill="x", expand=True)
            
            labels = {}
            labels['count'] = tk.Label(stats_container, text="N: --", 
                                      font=("Arial", 7), fg="gray")
            labels['count'].pack(side="left", padx=3)
            
            labels['last'] = tk.Label(stats_container, text="Last: --s", 
                                     font=("Arial", 7), fg="gray")
            labels['last'].pack(side="left", padx=3)
            
            labels['avg'] = tk.Label(stats_container, text="Avg: --s", 
                                    font=("Arial", 7, "bold"), fg="gray")
            labels['avg'].pack(side="left", padx=3)
            
            labels['min'] = tk.Label(stats_container, text="Min: --s", 
                                    font=("Arial", 7), fg="gray")
            labels['min'].pack(side="left", padx=3)
            
            labels['max'] = tk.Label(stats_container, text="Max: --s", 
                                    font=("Arial", 7), fg="gray")
            labels['max'].pack(side="left", padx=3)
            
            self.phase_stat_labels[idx] = labels

        tk.Button(frame_phase_stats, text="📊 Show Phase Chart", 
                 command=self.show_phase_duration_chart,
                 font=("Arial", 8)).pack(pady=3)

        # ✅ CLEAR PHASE STATS DATA
        self.phase_stats_data = {}

        
        # Controls
        frame_ctrl = tk.Frame(self.tab_single)
        frame_ctrl.pack(fill="x", padx=10, pady=5)
        
        btn_frame = tk.Frame(frame_ctrl)
        btn_frame.pack(fill="x")
        
        self.btn_single_start = tk.Button(btn_frame, text="▶ START", 
                                         command=self.start_single_comparison,
                                         bg="#28a745", fg="white", 
                                         font=("Arial", 10, "bold"))
        self.btn_single_start.pack(side="left", expand=True, fill="x", padx=2)
        
        self.btn_single_stop = tk.Button(btn_frame, text="⏹ STOP", 
                                        command=self.stop_simulation,
                                        bg="#dc3545", fg="white", 
                                        font=("Arial", 10, "bold"), state="disabled")
        self.btn_single_stop.pack(side="right", expand=True, fill="x", padx=2)
        
        self.on_run_mode_change()
    
    def update_settings_indicator(self):
        """Update indicator showing if custom settings are active"""
        parts = []
        if self.use_custom_model.get():
            parts.append("📦 Custom Model")
        if self.use_custom_route.get():
            parts.append("🛣️ Custom Route")
        
        if parts:
            self.settings_indicator.config(text="⚙️ Using: " + ", ".join(parts), fg="blue")
        else:
            self.settings_indicator.config(text="", fg="gray")
    
    def create_multi_tab(self):
        top_frame = tk.Frame(self.tab_multi)
        top_frame.pack(fill="x", padx=10, pady=5)
        
        tk.Label(top_frame, text="Select models:", font=("Arial", 9, "bold")).pack(side="left")
        
        tk.Button(top_frame, text="⚙️", command=lambda: self.notebook.select(2),
                 font=("Arial", 9)).pack(side="right", padx=2)
        
        self.btn_refresh_multi = tk.Button(top_frame, text="🔄", command=self.refresh_models,
                                          font=("Arial", 9), bg="#17a2b8", fg="white")
        self.btn_refresh_multi.pack(side="right", padx=2)
        
        # Model Selection
        frame_select = tk.LabelFrame(self.tab_multi, text="📊 Models & GUI", font=("Arial", 9, "bold"))
        frame_select.pack(fill="x", padx=10, pady=5)
        
        self.multi_model_vars = {}
        self.multi_gui_vars = {}
        
        for name, color in [("Baseline", "blue"), ("DQN", "red"), ("PPO", "green"), ("A2C", "orange")]:
            row = tk.Frame(frame_select)
            row.pack(fill="x", padx=5, pady=1)
            
            icon = "🛑" if name == "Baseline" else "🤖"
            tk.Label(row, text=f"{icon} {name}", font=("Arial", 9), 
                    fg=color, width=10, anchor="w").pack(side="left")
            
            self.multi_model_vars[name] = tk.BooleanVar(value=True)
            tk.Checkbutton(row, variable=self.multi_model_vars[name], 
                          command=self.update_multi_status).pack(side="left", padx=15)
            
            self.multi_gui_vars[name] = tk.BooleanVar(value=True)
            tk.Checkbutton(row, text="GUI", variable=self.multi_gui_vars[name], 
                          font=("Arial", 8)).pack(side="left", padx=10)
        
        btn_frame = tk.Frame(frame_select)
        btn_frame.pack(pady=3)
        
        tk.Button(btn_frame, text="All", command=self.select_all_models, 
                 font=("Arial", 8)).pack(side="left", padx=2)
        tk.Button(btn_frame, text="None", command=self.deselect_all_models, 
                 font=("Arial", 8)).pack(side="left", padx=2)
        
        self.multi_status_label = tk.Label(frame_select, text="", font=("Arial", 8), fg="green")
        self.multi_status_label.pack()
        
        # Progress Display
        frame_progress = tk.LabelFrame(self.tab_multi, text="📈 Progress", font=("Arial", 9, "bold"))
        frame_progress.pack(fill="both", expand=True, padx=10, pady=5)
        
        self.multi_progress_labels = {}
        for name, color in [("Baseline", "blue"), ("DQN", "red"), ("PPO", "green"), ("A2C", "orange")]:
            row = tk.Frame(frame_progress)
            row.pack(fill="x", padx=5, pady=2)
            
            tk.Label(row, text=f"{name}:", font=("Arial", 9, "bold"), 
                    fg=color, width=10, anchor="w").pack(side="left")
            
            status_lbl = tk.Label(row, text="--", font=("Arial", 9), 
                                 fg="gray", width=12, anchor="w")
            status_lbl.pack(side="left")
            
            metric_lbl = tk.Label(row, text="", font=("Arial", 8), fg="gray")
            metric_lbl.pack(side="left")
            
            self.multi_progress_labels[name] = {'status': status_lbl, 'metric': metric_lbl}
        
        # Controls
        frame_ctrl = tk.Frame(self.tab_multi)
        frame_ctrl.pack(fill="x", padx=10, pady=5)
        
        btn_frame = tk.Frame(frame_ctrl)
        btn_frame.pack(fill="x")
        
        self.btn_multi_start = tk.Button(btn_frame, text="🚀 RUN PARALLEL", 
                                        command=self.start_multi_comparison,
                                        bg="#6f42c1", fg="white", 
                                        font=("Arial", 10, "bold"))
        self.btn_multi_start.pack(side="left", expand=True, fill="x", padx=2)
        
        self.btn_multi_stop = tk.Button(btn_frame, text="⏹ STOP", 
                                       command=self.stop_simulation,
                                       bg="#dc3545", fg="white", 
                                       font=("Arial", 10, "bold"), state="disabled")
        self.btn_multi_stop.pack(side="right", expand=True, fill="x", padx=2)
        
        self.update_multi_status()
    
    def refresh_models(self):
        self.model_cache.clear()
        info_parts = []
        
        for algo in ["PPO", "A2C", "DQN", "TD3"]:
            model_path, vec_path = self._find_model(algo)
            if model_path:
                mtime = Path(model_path).stat().st_mtime
                mtime_str = datetime.fromtimestamp(mtime).strftime("%H:%M")
                
                frame_stack, base_obs_size = self._detect_frame_stack(algo, model_path)
                
                self.model_cache[algo] = {
                    'model_path': model_path,
                    'vec_path': vec_path,
                    'mtime': mtime_str,
                    'frame_stack': frame_stack,
                    'base_obs_size': base_obs_size
                }
                info_parts.append(f"{algo}✓")
            else:
                info_parts.append(f"{algo}✗")
        
        self.model_info_label.config(text="Models: " + " | ".join(info_parts))
        self.update_settings_indicator()
        self.lbl_status.config(text=f"🔄 Refreshed at {datetime.now().strftime('%H:%M:%S')}")
    
    def on_single_env_change(self):
        if self.is_running:
            return
        if self.single_env_var.get() == "TD3":
            self.algo_combo.config(values=["TD3"])
            self.single_algo_var.set("TD3")
        else:
            self.algo_combo.config(values=["PPO", "A2C", "DQN"])
            if self.single_algo_var.get() == "TD3":
                self.single_algo_var.set("A2C")
    
    def on_run_mode_change(self):
        mode = self.single_run_mode_var.get()
        if mode == "both":
            self.run_mode_info.config(text="Chạy cả Baseline và AI")
            self.single_baseline_gui_cb.config(state="normal")
            self.single_ai_gui_cb.config(state="normal")
            self.frame_single_base.pack(side="left", fill="both", expand=True, padx=3)
            self.frame_single_ai.pack(side="right", fill="both", expand=True, padx=3)
        elif mode == "baseline":
            self.run_mode_info.config(text="Chỉ chạy Baseline")
            self.single_baseline_gui_cb.config(state="normal")
            self.single_ai_gui_cb.config(state="disabled")
            self.frame_single_base.pack(side="left", fill="both", expand=True, padx=3)
            self.frame_single_ai.pack_forget()
        else:
            self.run_mode_info.config(text="Chỉ chạy AI Model")
            self.single_baseline_gui_cb.config(state="disabled")
            self.single_ai_gui_cb.config(state="normal")
            self.frame_single_base.pack_forget()
            self.frame_single_ai.pack(side="left", fill="both", expand=True, padx=3)
    
    def select_all_models(self):
        for var in self.multi_model_vars.values():
            var.set(True)
        self.update_multi_status()
    
    def deselect_all_models(self):
        for var in self.multi_model_vars.values():
            var.set(False)
        self.update_multi_status()
    
    def update_multi_status(self):
        selected = [name for name, var in self.multi_model_vars.items() if var.get()]
        if selected:
            self.multi_status_label.config(text=f"Selected: {', '.join(selected)}", fg="green")
            self.btn_multi_start.config(state="normal")
        else:
            self.multi_status_label.config(text="Select at least one!", fg="red")
            self.btn_multi_start.config(state="disabled")
    
    def _find_model(self, algo_name):
        log_path = Path(LOG_DIR) / algo_name / "callbacks"
        checkpoints = log_path / "checkpoints"
        
        if not checkpoints.exists():
            return None, None
        
        zips = list(checkpoints.glob("*.zip"))
        if not zips:
            return None, None
        
        model_path = str(max(zips, key=lambda f: f.stat().st_mtime))
        
        vec_path = log_path / "vecnormalize_stats"
        vec_stats_path = None
        if vec_path.exists():
            v_files = list(vec_path.glob(f"{algo_name}_sumo_*.pkl"))
            if v_files:
                vec_stats_path = str(max(v_files, key=lambda f: f.stat().st_mtime))
        
        return model_path, vec_stats_path
    
    def _detect_frame_stack(self, algo_name, model_path):
        if algo_name == "TD3":
            return 1, 53
        
        try:
            algo_map = {"PPO": PPO, "A2C": A2C, "DQN": DQN}
            model = algo_map[algo_name].load(model_path)
            model_obs_size = model.observation_space.shape[0]
            
            # Thứ tự ưu tiên: 53, 65, 35, 71
            possible_base_sizes = [53, 65, 35, 71]
            
            # Kiểm tra exact match trước
            for base_size in possible_base_sizes:
                if model_obs_size == base_size:
                    return 1, base_size
            
            # Kiểm tra frame stack với từng base size
            for base_size in possible_base_sizes:
                if model_obs_size % base_size == 0:
                    frame_stack = model_obs_size // base_size
                    if 1 <= frame_stack <= 10:  # Giới hạn frame_stack hợp lý
                        return frame_stack, base_size
            
            # Fallback: thử chia cho 3 (frame stack phổ biến)
            if model_obs_size % 3 == 0:
                return 3, model_obs_size // 3
            
            # Cuối cùng: return model size trực tiếp
            print(f"⚠️ Cannot detect frame_stack for model_obs_size={model_obs_size}")
            return 1, model_obs_size
        except Exception as e:
            print(f"⚠️ Error detecting frame_stack: {e}")
            return 1, 65
    
    def update_worker_status(self, worker, status, color, metric=None):
        if self.current_mode == 'single':
            if worker == 'Baseline':
                self.single_base_status.config(text=status, fg=color)
            else:
                self.single_ai_status.config(text=status, fg=color)
        else:
            if worker in self.multi_progress_labels:
                self.multi_progress_labels[worker]['status'].config(text=status, fg=color)
                if metric:
                    self.multi_progress_labels[worker]['metric'].config(text=metric, fg=color)
    
    def start_single_comparison(self):
        algo_name = self.single_algo_var.get()
        env_type = self.single_env_var.get()
        run_mode = self.single_run_mode_var.get()
        
        # Get model settings from Settings tab
        if run_mode in ["both", "ai"]:
            model_path, vec_stats_path, frame_stack, base_obs_size = self.get_model_settings(algo_name)
            
            if not model_path:
                self.lbl_status.config(text=f"❌ Model {algo_name} not found! Check Settings or Refresh.")
                return
        else:
            model_path, vec_stats_path = None, None
            frame_stack = 1
            base_obs_size = 53
        
        config = TD3_CONFIG if env_type == "TD3" else CLASSIC_CONFIG

        # Get route from Settings tab
        route_file = self.get_route_file()
        
        if not route_file:
            route_file = config["route_file"]

        self.frame_single_ai.config(text=f"🤖 {algo_name}")
        self.update_settings_indicator()
        
        # Reset
        self.histories = {}
        self.results = {}
        self.ready_workers = set()
        self.processes = {}
        self.cmd_queues = {}
        self.current_metrics = {}
        self.phase_stats_data = {}
        
        self.result_queue = mp.Queue()
        self.stop_event = mp.Event()
        self.start_event = mp.Event()
        
        
        
        self.expected_workers = set()
        port_seed = 8000
        
        if run_mode in ["both", "baseline"]:
            self.cmd_queues['Baseline'] = mp.Queue()
            self.processes['Baseline'] = Process(
                target=model_worker,
                args=(config, 'Baseline', None, None, 1, base_obs_size, self.result_queue,
                      self.cmd_queues['Baseline'], self.stop_event, self.start_event,
                      port_seed, True, env_type, self.single_baseline_gui_var.get(), route_file)
            )
            self.processes['Baseline'].start()
            self.expected_workers.add('Baseline')
            port_seed += 1000
        
        if run_mode in ["both", "ai"]:
            self.cmd_queues[algo_name] = mp.Queue()
            self.processes[algo_name] = Process(
                target=model_worker,
                args=(config, algo_name, model_path, vec_stats_path, frame_stack, base_obs_size,
                      self.result_queue, self.cmd_queues[algo_name], self.stop_event, self.start_event,
                      port_seed, False, env_type, self.single_ai_gui_var.get(), route_file)
            )
            self.processes[algo_name].start()
            self.expected_workers.add(algo_name)
        
        self.current_mode = 'single'
        self.current_algo = algo_name
        self.current_run_mode = run_mode
        
        self.is_running = True
        self.btn_single_start.config(state="disabled")
        self.btn_single_stop.config(state="normal")
        self.single_winner.config(text="")
        
        for key in self.single_base_labels:
            self.single_base_labels[key].config(text=f"{key}: --", fg="gray")
        for key in self.single_ai_labels:
            self.single_ai_labels[key].config(text=f"{key}: --", fg="gray")
        
        # Reset phase stats display
        for idx in range(3):
            for lbl_key in self.phase_stat_labels[idx]:
                self.phase_stat_labels[idx][lbl_key].config(fg="gray")
        
        if run_mode in ["both", "baseline"]:
            self.single_base_status.config(text="Init...", fg="orange")
        if run_mode in ["both", "ai"]:
            self.single_ai_status.config(text="Init...", fg="orange")
        
        route_info = f" | Route: {Path(route_file).name}" if route_file else ""
        self.lbl_status.config(text=f"⏳ Starting {run_mode} (fs={frame_stack}){route_info}...")
        self.monitor_results()
    
    def start_multi_comparison(self):
        selected = [name for name, var in self.multi_model_vars.items() if var.get()]
        if not selected:
            return
        
        # Get route from Settings
        route_file = self.get_route_file()
        
        model_configs = {}
        for name in selected:
            if name != 'Baseline':
                model_path, vec_path, frame_stack, base_obs_size = self.get_model_settings(name)
                if not model_path:
                    self.lbl_status.config(text=f"❌ {name} not found!")
                    return
                model_configs[name] = (model_path, vec_path, frame_stack, base_obs_size)
        
        # Reset
        self.histories = {}
        self.results = {}
        self.ready_workers = set()
        self.processes = {}
        self.cmd_queues = {}
        self.current_metrics = {}
        self.phase_stats_data = {}
        
        self.result_queue = mp.Queue()
        self.stop_event = mp.Event()
        self.start_event = mp.Event()
        
        config = CLASSIC_CONFIG
        port_seed = 8000
        self.expected_workers = set()
        
        for name in selected:
            use_gui = self.multi_gui_vars[name].get()
            self.cmd_queues[name] = mp.Queue()
            
            if name == 'Baseline':
                self.processes[name] = Process(
                    target=model_worker,
                    args=(config, 'Baseline', None, None, 1, 53, self.result_queue,
                          self.cmd_queues[name], self.stop_event, self.start_event,
                          port_seed, True, "CLASSIC", use_gui, route_file)
                )
            else:
                model_path, vec_path, frame_stack, base_obs_size = model_configs[name]
                self.processes[name] = Process(
                    target=model_worker,
                    args=(config, name, model_path, vec_path, frame_stack, base_obs_size,
                          self.result_queue, self.cmd_queues[name], self.stop_event, self.start_event,
                          port_seed, False, "CLASSIC", use_gui, route_file)
                )
            
            self.processes[name].start()
            self.expected_workers.add(name)
            port_seed += 1000
        
        self.current_mode = 'multi'
        self.is_running = True
        self.btn_multi_start.config(state="disabled")
        self.btn_multi_stop.config(state="normal")
        
        for name in selected:
            self.multi_progress_labels[name]['status'].config(text="Init...", fg="orange")
        
        route_info = f" | Route: {Path(route_file).name}" if route_file else ""
        self.lbl_status.config(text=f"⏳ Starting: {', '.join(selected)}{route_info}")
        self.monitor_results()
    
    def update_phase_stats_display(self, phase_stats):
        """Update phase statistics display"""
        if self.current_mode != 'single':
            return
        
        for phase_idx in range(3):
            if phase_idx not in phase_stats:
                continue
            
            stats = phase_stats[phase_idx]
            labels = self.phase_stat_labels[phase_idx]
            
            labels['count'].config(text=f"N: {stats['count']}")
            
            if stats['count'] > 0:
                labels['last'].config(text=f"Last: {stats['last']:.1f}s")
                
                avg_val = stats['avg']
                if 20 <= avg_val <= 40:
                    avg_color = "green"
                elif 15 <= avg_val < 20 or 40 < avg_val <= 50:
                    avg_color = "orange"
                else:
                    avg_color = "red"
                
                labels['avg'].config(text=f"Avg: {avg_val:.1f}s", fg=avg_color)
                labels['min'].config(text=f"Min: {stats['min']:.1f}s")
                labels['max'].config(text=f"Max: {stats['max']:.1f}s")
            else:
                labels['last'].config(text="Last: --s")
                labels['avg'].config(text="Avg: --s")
                labels['min'].config(text="Min: --s")
                labels['max'].config(text="Max: --s")
    
    def show_phase_duration_chart(self):
        """Show phase durations chart - chỉ cho AI model"""
        if not self.phase_stats_data:
            self.lbl_status.config(text="⚠️ No phase data available yet!")
            return
        
        # ✅ LỌC CHỈ LẤY AI MODEL (loại bỏ Baseline)
        ai_phase_data = {k: v for k, v in self.phase_stats_data.items() 
                        if k != 'Baseline'}
        
        if not ai_phase_data:
            self.lbl_status.config(text="⚠️ No AI model phase data available!")
            return
        
        fig, save_path = self.chart_generator.generate_phase_comparison(ai_phase_data)
        
        if self.show_chart_popup.get():
            self.show_chart_window(fig, "Phase Duration Analysis (AI Models Only)")
        
        self.lbl_status.config(text=f"📊 Phase chart saved: {save_path.name}")
    
    def monitor_results(self):
        if not self.is_running:
            return
        
        try:
            while True:
                try:
                    msg = self.result_queue.get_nowait()
                    self.handle_message(msg)
                except queue.Empty:
                    break
            
            if self.ready_workers == self.expected_workers and not self.start_event.is_set():
                self.start_event.set()
                self.lbl_status.config(text="▶️ Running...")
            
            if set(self.results.keys()) == self.expected_workers:
                self.finalize_comparison()
                return
            
            self.root.after(50, self.monitor_results)
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
            self.stop_simulation()
    
    def handle_message(self, msg):
        msg_type = msg.get('type')
        worker = msg.get('worker')
        
        if msg_type == 'ready':
            self.ready_workers.add(worker)
            self.update_worker_status(worker, "Ready", "orange")
        
        elif msg_type == 'step':
            if self.start_event.is_set():
                if worker not in self.current_metrics:
                    self.current_metrics[worker] = {
                        'sim_time': 0, 'total_wait': 0, 'max_wait': 0, 'halt': 0,
                        'peak_total_wait': 0, 'peak_max_wait': 0, 'peak_halt': 0
                    }
                
                self.current_metrics[worker]['sim_time'] = msg['sim_time']
                self.current_metrics[worker]['total_wait'] = msg['total_wait']
                self.current_metrics[worker]['max_wait'] = msg['max_wait']
                self.current_metrics[worker]['halt'] = msg['halt']
                
                self.current_metrics[worker]['peak_total_wait'] = max(
                    self.current_metrics[worker]['peak_total_wait'], msg['total_wait'])
                self.current_metrics[worker]['peak_max_wait'] = max(
                    self.current_metrics[worker]['peak_max_wait'], msg['max_wait'])
                self.current_metrics[worker]['peak_halt'] = max(
                    self.current_metrics[worker]['peak_halt'], msg['halt'])
                
                self.update_metrics_with_comparison(worker, msg)
                
                metric = f"W:{msg['total_wait']:.0f} H:{msg['halt']}"
                self.update_worker_status(worker, "Running", "blue", metric)
            
            # ✅ CHỈ UPDATE PHASE STATS NẾU CÓ DATA
            phase_stats = msg.get('phase_stats', {})
            if phase_stats:  # Chỉ update khi có data (không rỗng)
                self.phase_stats_data[worker] = phase_stats
                if self.current_mode == 'single':
                    self.update_phase_stats_display(phase_stats)
        
        elif msg_type == 'finished':
            self.results[worker] = msg
            self.histories[worker] = msg.get('history')
            self.show_final_metrics(worker, msg)
            self.update_worker_status(worker, "✅ Done", "green", 
                                    f"PeakW:{msg['max_total_wait']:.0f}s")
            
            # ✅ CHỈ UPDATE PHASE STATS NẾU CÓ DATA
            phase_stats = msg.get('phase_stats', {})
            if phase_stats:
                self.phase_stats_data[worker] = phase_stats
                if self.current_mode == 'single':
                    self.update_phase_stats_display(phase_stats)
        
        elif msg_type == 'error':
            self.update_worker_status(worker, "❌ Error", "red")
            print(f"❌ {worker} error: {msg.get('error')}")


    def show_final_metrics(self, worker, msg):
        if self.current_mode != 'single':
            return
        
        run_mode = self.current_run_mode
        algo = self.current_algo
        
        if worker in self.current_metrics:
            peak_total_wait = self.current_metrics[worker]['peak_total_wait']
            peak_max_wait = self.current_metrics[worker]['peak_max_wait']
            peak_halt = self.current_metrics[worker]['peak_halt']
        else:
            peak_total_wait = msg.get('max_total_wait', 0)
            peak_max_wait = msg.get('max_wait', 0)
            peak_halt = msg.get('max_halt', 0)
        
        finish_time = msg.get('finish_time', 0)
        
        if worker == 'Baseline':
            labels = self.single_base_labels
        else:
            labels = self.single_ai_labels
        
        labels['Sim Time'].config(text=f"Sim Time: {finish_time:.0f}s", fg="black")
        labels['Total Wait'].config(text=f"Peak Wait: {peak_total_wait:.0f}s")
        labels['Max Wait'].config(text=f"Max Wait: {peak_max_wait:.0f}s")
        labels['Halting'].config(text=f"Peak Halt: {peak_halt}")
        
        if run_mode == "both":
            other_worker = algo if worker == 'Baseline' else 'Baseline'
            if other_worker in self.results:
                self._update_final_colors()
    
    def _update_final_colors(self):
        algo = self.current_algo
        
        if 'Baseline' not in self.current_metrics or algo not in self.current_metrics:
            return
        
        base_metrics = self.current_metrics['Baseline']
        ai_metrics = self.current_metrics[algo]
        
        base_labels = self.single_base_labels
        ai_labels = self.single_ai_labels
        
        # Compare Total Wait
        base_wait = base_metrics['peak_total_wait']
        ai_wait = ai_metrics['peak_total_wait']
        
        if base_wait < ai_wait:
            base_labels['Total Wait'].config(fg="green")
            ai_labels['Total Wait'].config(fg="red")
        elif ai_wait < base_wait:
            base_labels['Total Wait'].config(fg="red")
            ai_labels['Total Wait'].config(fg="green")
        else:
            base_labels['Total Wait'].config(fg="gray")
            ai_labels['Total Wait'].config(fg="gray")
        
        # Compare Max Wait
        base_max = base_metrics['peak_max_wait']
        ai_max = ai_metrics['peak_max_wait']
        
        if base_max < ai_max:
            base_labels['Max Wait'].config(fg="green")
            ai_labels['Max Wait'].config(fg="red")
        elif ai_max < base_max:
            base_labels['Max Wait'].config(fg="red")
            ai_labels['Max Wait'].config(fg="green")
        else:
            base_labels['Max Wait'].config(fg="gray")
            ai_labels['Max Wait'].config(fg="gray")
        
        # Compare Halting
        base_halt = base_metrics['peak_halt']
        ai_halt = ai_metrics['peak_halt']
        
        if base_halt < ai_halt:
            base_labels['Halting'].config(fg="green")
            ai_labels['Halting'].config(fg="red")
        elif ai_halt < base_halt:
            base_labels['Halting'].config(fg="red")
            ai_labels['Halting'].config(fg="green")
        else:
            base_labels['Halting'].config(fg="gray")
            ai_labels['Halting'].config(fg="gray")
        
        base_labels['Total Wait'].config(text=f"Peak Wait: {base_wait:.0f}s")
        ai_labels['Total Wait'].config(text=f"Peak Wait: {ai_wait:.0f}s")
        base_labels['Max Wait'].config(text=f"Max Wait: {base_max:.0f}s")
        ai_labels['Max Wait'].config(text=f"Max Wait: {ai_max:.0f}s")
        base_labels['Halting'].config(text=f"Peak Halt: {base_halt}")
        ai_labels['Halting'].config(text=f"Peak Halt: {ai_halt}")
    
    def update_metrics_with_comparison(self, worker, msg):
        if self.current_mode != 'single':
            return
        
        run_mode = self.current_run_mode
        algo = self.current_algo
        
        base_labels = self.single_base_labels
        ai_labels = self.single_ai_labels
        
        if run_mode != "both":
            if worker == 'Baseline':
                base_labels['Sim Time'].config(text=f"Sim Time: {msg['sim_time']:.0f}s", fg="gray")
                base_labels['Total Wait'].config(text=f"Total Wait: {msg['total_wait']:.0f}s", fg="gray")
                base_labels['Max Wait'].config(text=f"Max Wait: {msg['max_wait']:.0f}s", fg="gray")
                base_labels['Halting'].config(text=f"Halting: {msg['halt']}", fg="gray")
            else:
                ai_labels['Sim Time'].config(text=f"Sim Time: {msg['sim_time']:.0f}s", fg="gray")
                ai_labels['Total Wait'].config(text=f"Total Wait: {msg['total_wait']:.0f}s", fg="gray")
                ai_labels['Max Wait'].config(text=f"Max Wait: {msg['max_wait']:.0f}s", fg="gray")
                ai_labels['Halting'].config(text=f"Halting: {msg['halt']}", fg="gray")
            return
        
        base_metrics = self.current_metrics.get('Baseline')
        ai_metrics = self.current_metrics.get(algo)
        
        if not base_metrics or not ai_metrics:
            if worker == 'Baseline':
                base_labels['Sim Time'].config(text=f"Sim Time: {msg['sim_time']:.0f}s", fg="gray")
                base_labels['Total Wait'].config(text=f"Total Wait: {msg['total_wait']:.0f}s", fg="gray")
                base_labels['Max Wait'].config(text=f"Max Wait: {msg['max_wait']:.0f}s", fg="gray")
                base_labels['Halting'].config(text=f"Halting: {msg['halt']}", fg="gray")
            else:
                ai_labels['Sim Time'].config(text=f"Sim Time: {msg['sim_time']:.0f}s", fg="gray")
                ai_labels['Total Wait'].config(text=f"Total Wait: {msg['total_wait']:.0f}s", fg="gray")
                ai_labels['Max Wait'].config(text=f"Max Wait: {msg['max_wait']:.0f}s", fg="gray")
                ai_labels['Halting'].config(text=f"Halting: {msg['halt']}", fg="gray")
            return
        
        def get_colors(base_val, ai_val):
            if base_val < ai_val:
                return ("green", "red")
            elif ai_val < base_val:
                return ("red", "green")
            else:
                return ("gray", "gray")
        
        base_color, ai_color = get_colors(base_metrics['total_wait'], ai_metrics['total_wait'])
        base_labels['Total Wait'].config(text=f"Total Wait: {base_metrics['total_wait']:.0f}s", fg=base_color)
        ai_labels['Total Wait'].config(text=f"Total Wait: {ai_metrics['total_wait']:.0f}s", fg=ai_color)
        
        base_color, ai_color = get_colors(base_metrics['max_wait'], ai_metrics['max_wait'])
        base_labels['Max Wait'].config(text=f"Max Wait: {base_metrics['max_wait']:.0f}s", fg=base_color)
        ai_labels['Max Wait'].config(text=f"Max Wait: {ai_metrics['max_wait']:.0f}s", fg=ai_color)
        
        base_color, ai_color = get_colors(base_metrics['halt'], ai_metrics['halt'])
        base_labels['Halting'].config(text=f"Halting: {base_metrics['halt']}", fg=base_color)
        ai_labels['Halting'].config(text=f"Halting: {ai_metrics['halt']}", fg=ai_color)
        
        base_labels['Sim Time'].config(text=f"Sim Time: {base_metrics['sim_time']:.0f}s", fg="gray")
        ai_labels['Sim Time'].config(text=f"Sim Time: {ai_metrics['sim_time']:.0f}s", fg="gray")
    
    def finalize_comparison(self):
        # Update chart generator output dir
        self.chart_generator.output_dir = Path(self.chart_output_dir.get())
        self.chart_generator.output_dir.mkdir(exist_ok=True)
        
        if self.current_mode == 'single':
            run_mode = self.current_run_mode
            algo = self.current_algo
            
            if self.auto_generate_chart.get() and len(self.histories) >= 1:
                if run_mode == "both" and 'Baseline' in self.histories and algo in self.histories:
                    fig, save_path = self.chart_generator.generate_single_comparison(
                        self.histories['Baseline'], self.histories[algo], algo)
                    if self.show_chart_popup.get():
                        self.show_chart_window(fig, f"{algo} vs Baseline")
                    self.lbl_status.config(text=f"✅ Chart saved: {save_path.name}")
                elif run_mode == "baseline" and 'Baseline' in self.histories:
                    fig, save_path = self.chart_generator.generate_single_run(
                        self.histories['Baseline'], 'Baseline')
                    if self.show_chart_popup.get():
                        self.show_chart_window(fig, "Baseline Run")
                elif run_mode == "ai" and algo in self.histories:
                    fig, save_path = self.chart_generator.generate_single_run(
                        self.histories[algo], algo)
                    if self.show_chart_popup.get():
                        self.show_chart_window(fig, f"{algo} Run")
            
            if run_mode == "both" and 'Baseline' in self.current_metrics and algo in self.current_metrics:
                base_peak = self.current_metrics['Baseline']['peak_total_wait']
                ai_peak = self.current_metrics[algo]['peak_total_wait']
                
                if ai_peak < base_peak:
                    pct = ((base_peak - ai_peak) / base_peak) * 100
                    self.single_winner.config(text=f"🏆 {algo} WINS! ({pct:.1f}% better)", fg="green")
                elif base_peak < ai_peak:
                    pct = ((ai_peak - base_peak) / ai_peak) * 100
                    self.single_winner.config(text=f"🏆 BASELINE WINS! ({pct:.1f}% better)", fg="blue")
                else:
                    self.single_winner.config(text="🤝 TIE!", fg="gray")
        else:
            if self.auto_generate_chart.get() and len(self.histories) >= 1:
                fig1, _ = self.chart_generator.generate_multi_comparison(self.histories)
                if self.show_chart_popup.get():
                    self.show_chart_window(fig1, "Multi-Model Comparison")
                
                if len(self.results) >= 2:
                    fig2, _ = self.chart_generator.generate_summary_bars(self.results)
                    if self.show_chart_popup.get():
                        self.show_chart_window(fig2, "Summary")
        
        if not self.auto_generate_chart.get():
            self.lbl_status.config(text="✅ Complete!")
        
        self.stop_simulation()
    
    def show_chart_window(self, fig, title):
        win = tk.Toplevel(self.root)
        win.title(title)
        win.geometry("900x600")
        
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        btn_frame = tk.Frame(win)
        btn_frame.pack(pady=5)
        
        def save_chart():
            filepath = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
                initialdir=self.chart_output_dir.get()
            )
            if filepath:
                fig.savefig(filepath, dpi=150, bbox_inches='tight')
                self.lbl_status.config(text=f"💾 Saved: {Path(filepath).name}")
        
        tk.Button(btn_frame, text="💾 Save", command=save_chart, 
                 font=("Arial", 9)).pack(side="left", padx=5)
        tk.Button(btn_frame, text="Close", command=win.destroy, 
                 font=("Arial", 9)).pack(side="left", padx=5)
    
    def stop_simulation(self):
        self.is_running = False
        
        if self.stop_event:
            self.stop_event.set()
        
        for q in self.cmd_queues.values():
            try:
                q.put('stop')
            except:
                pass
        
        for p in self.processes.values():
            if p and p.is_alive():
                p.join(timeout=2)
                if p.is_alive():
                    p.terminate()
        
        self.processes = {}
        self.cmd_queues = {}
        self.result_queue = None
        self.stop_event = None
        self.start_event = None
        
        self.btn_single_start.config(state="normal")
        self.btn_single_stop.config(state="disabled")
        self.btn_multi_start.config(state="normal")
        self.btn_multi_stop.config(state="disabled")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    
    if 'SUMO_HOME' in os.environ:
        sys.path.append(os.path.join(os.environ['SUMO_HOME'], 'tools'))
    else:
        sys.path.append(r"C:\Program Files (x86)\Eclipse\Sumo\tools")
    
    root = tk.Tk()
    app = FlexibleSumoDashboard(root)
    root.mainloop()