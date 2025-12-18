# ============================================
# MÔI TRƯỜNG GYMNASIUM CHO TD3 ĐIỀU KHIỂN ĐÈN SUMO (J2)
# FIXED VERSION - Compatible với compare_dashboard.py
# Tích hợp TrafficMetrics để track chi tiết
# ============================================

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import traci
from sumolib import checkBinary
import time
import os
import sys
import subprocess
import socket
from contextlib import closing

from .config import SUMO_CFG, TLS_ID, USE_GUI, STEP_LENGTH
from .vehicle_logic import apply_special_bike_logic
from .reward import compute_reward, reset_reward_state

# Import TrafficMetrics
try:
    from .TrafficMetrics import TrafficMetrics
except ImportError:
    print("⚠️ TrafficMetrics not found, using basic metrics")
    TrafficMetrics = None


class SumoTrafficEnvTD3(gym.Env):
    """
    Môi trường SUMO cho TD3 tại nút J2.
    
    FIXED: 
    - Tích hợp TrafficMetrics để thu thập metrics chi tiết
    - Tương thích với compare_dashboard.py
    - Support SubprocVecEnv với port & label management
    """

    metadata = {"render_modes": ["human"], "render_fps": 30}

    # ============================================
    def __init__(
        self,
        sumocfg_path=None,
        tls_id=None,
        gui=False,
        is_test=False,
        base_line_test=False,
        port_seed=0,
        algo_name=None,
        is_evaluate=False,
        log_each_step=False
    ):
        super().__init__()

        # ----- DASHBOARD COMPATIBILITY FLAGS -----
        self.is_test = is_test
        self.base_line_test = base_line_test
        self.is_evaluate = is_evaluate
        self.log_each_step = log_each_step
        self.port_seed = port_seed
        self.algo_name = algo_name or "TD3"
        
        if base_line_test:
            self.algo_name = f"baseline_{algo_name}"

        # ----- CẤU HÌNH THỜI GIAN -----
        self.use_gui = gui if not base_line_test else True
        self.step_length = float(STEP_LENGTH)

        # RL ra quyết định mỗi 5 giây
        self.decision_interval = 5.0
        self.steps_per_decision = max(1, int(self.decision_interval / self.step_length))

        # Mỗi pha xanh giữ tối thiểu 10s
        self.min_green = 10.0
        # Pha vàng 3s
        self.yellow_duration = 3.0

        # ----- TLS PHA -----
        self.green_phases = [0, 2]
        self.yellow_phases = [1, 3]

        # Trạng thái pha hiện tại
        self.current_phase_index = 0
        self.in_yellow = False
        self.time_in_phase = 0.0
        self.pending_green_idx = None

        # ----- ACTION SPACE -----
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([+1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # ----- OBS SPACE -----
        self.edges = ["-E2", "-E3", "-E4"]
        self.main_edges = ["-E2", "-E4"]
        self.side_edge = "-E3"

        self.observation_space = spaces.Box(
            low=0.0,
            high=1000.0,
            shape=(6,),
            dtype=np.float32,
        )

        # ----- BIẾN ĐẾM -----
        self.sumo_started = False
        self.step_count_sim = 0
        self.step_count_decision = 0
        
        # ----- SUMO PROCESS & PORT -----
        self.sumo_process = None
        self.port = None
        self.label = None
        
        # ----- CONFIG PATHS -----
        self.sumocfg_path = sumocfg_path or SUMO_CFG
        self.tls_id = tls_id or TLS_ID
        
        # ----- SUMO BINARY -----
        import shutil
        if self.use_gui:
            self.sumo_binary = shutil.which("sumo-gui") or os.path.join(
                os.environ.get('SUMO_HOME', ''), 'bin', 'sumo-gui'
            )
        else:
            self.sumo_binary = shutil.which("sumo") or os.path.join(
                os.environ.get('SUMO_HOME', ''), 'bin', 'sumo'
            )

        # ----- TRAFFIC METRICS TRACKING -----
        # Khởi tạo TrafficMetrics nếu có
        if TrafficMetrics:
            self.traffic_metrics = TrafficMetrics(sample_interval=1)
        else:
            self.traffic_metrics = None
        
        # Basic metrics tracking (fallback)
        self.total_waiting_time = 0.0
        self.max_waiting_time = 0.0
        self.total_halting = 0
        self.simulation_time = 0.0
        
        # Vehicle details từ TrafficMetrics
        self.vehicle_detail = None
        
        # ----- BASELINE PHASE CYCLE -----
        if self.base_line_test:
            # Fixed timing: 30s MAIN -> 30s SIDE (example)
            self.phase_cycle = [0] * 6 + [1] * 6  # 6 decisions * 5s = 30s each
            self.current_phase_cycle_idx = 0

        # ----- BRANCH CONFIG (for TrafficMetrics) -----
        # Định nghĩa branches cho environment của bạn
        # Điều chỉnh theo cấu trúc đường của bạn
        self.branches = [
            {"main_straight_0": "-E2"}, 
            {"main_straight_1": "-E4"}, 
            {"side_branch_2": "-E3"}
        ]
        
        # ----- REWARD TRACKING -----
        self.total_reward = 0.0
        self.total_step = 0

    # ============================================
    # HÀM PHỤ LÀM VIỆC VỚI SUMO
    # ============================================

    def _start_sumo(self):
        """Khởi động SUMO với port tự động và Label riêng biệt"""
        self.port = self._find_free_port(self.port_seed)
        self.label = f"sumo_{self.port}"

        if not os.path.exists(self.sumocfg_path):
            raise FileNotFoundError(f"File SUMO config không tồn tại: {self.sumocfg_path}")

        sumo_cmd = [
            self.sumo_binary,
            "-c", self.sumocfg_path,
            "--remote-port", str(self.port),
            "--step-length", str(self.step_length),
            "--time-to-teleport", "-1",
            "--no-warnings", "true",
            "--no-step-log", "true",
            "--collision.action", "warn",
            "--quit-on-end", "true",
            "--waiting-time-memory", "10000",
            "--start",
        ]

        # Window positioning cho dashboard
        if self.base_line_test:
            sumo_cmd.extend(["--window-pos", "0,0", "--window-size", "800,800"])
        else:
            sumo_cmd.extend(["--window-pos", "810,0", "--window-size", "800,800"])

        print(f"🔧 [{self.label}] Starting SUMO on port {self.port}...")
        self.sumo_process = subprocess.Popen(
            sumo_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        time.sleep(2)
        
        # Kết nối TraCI
        max_retries = 15
        for retry in range(max_retries):
            try:
                print(f"   🔌 [{self.label}] Connecting TraCI (attempt {retry+1}/{max_retries})...")
                traci.init(self.port, label=self.label)
                traci.switch(self.label)
                print(f"✅ [{self.label}] TraCI connected!")
                self.sumo_started = True
                time.sleep(0.5)
                return
            except traci.exceptions.TraCIException as e:
                time.sleep(1)
        
        raise RuntimeError(f"❌ Cannot connect to {self.label} after {max_retries} attempts.")

    def _close_sumo(self):
        """Đóng SUMO an toàn"""
        if self.sumo_started:
            try:
                if hasattr(self, 'label'):
                    conn = traci.getConnection(self.label)
                    if conn:
                        conn.close()
            except:
                pass
            
            try:
                if self.sumo_process:
                    self.sumo_process.kill()
                    self.sumo_process.wait(timeout=5)
                    self.sumo_process = None
            except:
                pass
            
            self.sumo_started = False
            time.sleep(1.0)

    def _find_free_port(self, seed=0):
        """Tìm port rảnh tự động"""
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
            s.bind(('', 0))
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            port = s.getsockname()[1]
            return port

    # ============================================
    # ĐIỀU KHIỂN PHA ĐÈN
    # ============================================

    def _set_green(self, idx: int):
        """Bật trực tiếp pha XANH idx (0: main, 1: side)."""
        phase_id = self.green_phases[idx]
        traci.trafficlight.setPhase(self.tls_id, phase_id)
        traci.trafficlight.setPhaseDuration(self.tls_id, 1_000_000)

        self.current_phase_index = idx
        self.in_yellow = False
        self.pending_green_idx = None
        self.time_in_phase = 0.0

    def _start_yellow(self, next_idx: int):
        """Bắt đầu pha vàng, chuẩn bị chuyển sang green idx = next_idx."""
        yellow_id = self.yellow_phases[self.current_phase_index]
        traci.trafficlight.setPhase(self.tls_id, yellow_id)
        traci.trafficlight.setPhaseDuration(self.tls_id, 1_000_000)

        self.in_yellow = True
        self.pending_green_idx = next_idx
        self.time_in_phase = 0.0

    # ============================================
    # HÀM TIỆN ÍCH ĐẾM XE / STATE
    # ============================================

    def _get_state(self):
        """
        Trả về obs = [queue_-E2, queue_-E3, queue_-E4,
                      wait_-E2,  wait_-E3,  wait_-E4]
        """
        queues = []
        waits = []

        for e in self.edges:
            q = traci.edge.getLastStepHaltingNumber(e)
            vehs = traci.edge.getLastStepVehicleIDs(e)
            total_wait = 0.0
            for vid in vehs:
                try:
                    total_wait += traci.vehicle.getAccumulatedWaitingTime(vid)
                except traci.TraCIException:
                    pass

            queues.append(q)
            waits.append(total_wait / 10.0)

        return np.array(queues + waits, dtype=np.float32)

    def _get_demand_for_green_idx(self, green_idx: int) -> int:
        """
        Đếm số xe đang có trên HƯỚNG được phục vụ bởi pha xanh green_idx.
        """
        edges = self.main_edges if green_idx == 0 else [self.side_edge]
        cnt = 0
        for e in edges:
            try:
                cnt += traci.edge.getLastStepVehicleNumber(e)
            except traci.TraCIException:
                pass
        return cnt

    def _update_metrics_from_traffic_metrics(self):
        """
        Cập nhật metrics từ TrafficMetrics._get_vehicle_detail()
        Trích xuất thông tin cần thiết cho dashboard
        """
        try:
            if not self.traffic_metrics:
                return
            
            # Gọi _get_vehicle_detail từ TrafficMetrics
            self.vehicle_detail = self.traffic_metrics._get_vehicle_detail(self.branches)
            
            # Extract metrics từ vehicle_detail
            # vehicle_detail trả về: [branch_metrics, current_branch_vehicle_ids, current_vehicle_ids, 
            #                         vehicle_details, phase_waiting_times, current_phase_vehicle_ids, 
            #                         total_wait_time, branch_halting_depths, total_halting_depth, 
            #                         total_lane_length, traffic_metrics]
            
            branch_metrics = self.vehicle_detail[0]
            traffic_metrics_dict = self.vehicle_detail[-1]  # Dict cuối cùng
            
            # Cập nhật metrics cho dashboard
            self.simulation_time = traci.simulation.getTime()
            
            # Total waiting time từ branch metrics
            self.total_waiting_time = sum(b['waiting_time'] for b in branch_metrics)
            
            # Max waiting time từ traffic_metrics dict
            self.max_waiting_time = traffic_metrics_dict.get('max_waiting_time', 0.0)
            
            # Total halting từ branch metrics
            self.total_halting = sum(b['total_halting'] for b in branch_metrics)
            
        except Exception as e:
            print(f"⚠️ Error in _update_metrics_from_traffic_metrics: {e}")
            # Fallback to basic metrics
            self._update_metrics_basic()

    def _update_metrics_basic(self):
        """Cập nhật metrics cơ bản (fallback khi không có TrafficMetrics)"""
        try:
            self.simulation_time = traci.simulation.getTime()
            
            total_wait = 0.0
            max_wait = 0.0
            total_halt = 0
            
            for e in self.edges:
                vehs = traci.edge.getLastStepVehicleIDs(e)
                total_halt += traci.edge.getLastStepHaltingNumber(e)
                
                for vid in vehs:
                    try:
                        wait_time = traci.vehicle.getAccumulatedWaitingTime(vid)
                        total_wait += wait_time
                        max_wait = max(max_wait, wait_time)
                    except:
                        pass
            
            self.total_waiting_time = total_wait
            self.max_waiting_time = max_wait
            self.total_halting = total_halt
            
        except Exception as e:
            print(f"⚠️ Error updating basic metrics: {e}")

    # ============================================
    # GYM API
    # ============================================

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Restart SUMO
        self._close_sumo()
        self._start_sumo()

        if hasattr(self, 'label'):
            traci.switch(self.label)

        self.step_count_sim = 0
        self.step_count_decision = 0
        reset_reward_state()

        # Bắt đầu bằng pha MAIN xanh
        self._set_green(0)
        
        # Reset baseline cycle
        if self.base_line_test:
            self.current_phase_cycle_idx = 0

        # Reset TrafficMetrics nếu có
        if self.traffic_metrics:
            self.traffic_metrics = TrafficMetrics(sample_interval=1)

        # Reset metrics
        self.total_waiting_time = 0.0
        self.max_waiting_time = 0.0
        self.total_halting = 0
        self.simulation_time = 0.0
        self.total_reward = 0.0
        self.total_step = 0

        # Warm-up 5s
        warm_steps = max(1, int(5.0 / self.step_length))
        for _ in range(warm_steps):
            apply_special_bike_logic()
            traci.simulationStep()
            self.step_count_sim += 1
            self.time_in_phase += self.step_length

        # Lấy vehicle detail ban đầu
        if self.traffic_metrics:
            self.vehicle_detail = self.traffic_metrics._get_vehicle_detail(self.branches)

        obs = self._get_state()
        
        # if self.is_evaluate:
        #     print("-" * 66)
        #     print(f"\n{'Step':<10} | {'Keep (steps)':<12} | {'Phase':<10} | {'Completed':<12} | {'Avg Wait':<12}| {'Reward':<10}")
        
        return obs, {}

    # --------------------------------------------

    def step(self, action):
        """
        Mỗi lần step() ~ 5 giây mô phỏng (decision_interval).
        """
        if hasattr(self, 'label'):
            traci.switch(self.label)

        self.step_count_decision += 1
        self.total_step += 1

        # BASELINE MODE: Dùng fixed cycle thay vì action từ model
        if self.base_line_test:
            target_green_idx = self.phase_cycle[self.current_phase_cycle_idx]
            self.current_phase_cycle_idx = (self.current_phase_cycle_idx + 1) % len(self.phase_cycle)
        else:
            # Map action [-1,1] -> 0/1
            a_val = float(action[0])
            target_green_idx = 0 if a_val <= 0.0 else 1

        phase_changed = False

        # ==============================
        # 1) LOGIC CHỌN PHA
        # ==============================
        if not self.in_yellow:
            allow_switch = (self.time_in_phase >= self.min_green)
            want_switch = (target_green_idx != self.current_phase_index)

            demand_main = self._get_demand_for_green_idx(0)
            demand_side = self._get_demand_for_green_idx(1)

            current_demand = demand_main if self.current_phase_index == 0 else demand_side
            target_demand = demand_main if target_green_idx == 0 else demand_side
            other_demand = demand_side if self.current_phase_index == 0 else demand_main

            # RL switch
            rl_switch = allow_switch and want_switch and (target_demand > 0)

            # ANTI-STUCK
            force_switch = (
                allow_switch and
                current_demand == 0 and
                other_demand > 0
            )

            if rl_switch or force_switch:
                next_idx = target_green_idx if rl_switch else (1 - self.current_phase_index)
                self._start_yellow(next_idx)
                phase_changed = True

        # ==============================
        # 2) CHẠY SUMO TRONG 1 QUYẾT ĐỊNH RL
        # ==============================
        stop_early = False
        for _ in range(self.steps_per_decision):
            apply_special_bike_logic()
            
            try:
                # Check if simulation should stop
                if not traci.isLoaded():
                    stop_early = True
                    break
                
                vehs_on_network = traci.vehicle.getIDCount()
                min_expected = traci.simulation.getMinExpectedNumber()
                
                if vehs_on_network == 0 and min_expected <= 0:
                    stop_early = True
                    break
                
                traci.simulationStep()
                self.step_count_sim += 1
                self.time_in_phase += self.step_length

                # Nếu đang vàng và đã đủ yellow_duration -> chuyển sang green mới
                if self.in_yellow and self.time_in_phase >= self.yellow_duration:
                    self._set_green(self.pending_green_idx)
                    
            except Exception as e:
                print(f"❌ Error in simulation step: {e}")
                stop_early = True
                break

        # ==============================
        # 3) CẬP NHẬT METRICS TỪ TRAFFIC METRICS
        # ==============================
        if self.traffic_metrics:
            self._update_metrics_from_traffic_metrics()
        else:
            self._update_metrics_basic()

        # ==============================
        # 4) TÍNH OBS + REWARD
        # ==============================
        obs = self._get_state()
        reward, total_queue, total_wait = compute_reward(obs, phase_changed)
        
        self.total_reward += reward

        # ==============================
        # 5) UPDATE TRAFFIC METRICS HISTORY
        # ==============================
        if self.traffic_metrics and self.vehicle_detail:
            branch_metrics = self.vehicle_detail[0]
            traffic_metrics_dict = self.vehicle_detail[-1]
            
            self.traffic_metrics.update(
                current_reward=reward,
                branch_metrics=branch_metrics,
                traffic_metrics=traffic_metrics_dict
            )

        # ==============================
        # 6) ĐIỀU KIỆN KẾT THÚC EPISODE
        # ==============================
        terminated = stop_early
        truncated = False

        if not stop_early:
            try:
                if traci.simulation.getMinExpectedNumber() == 0:
                    terminated = True
            except:
                terminated = True

        # ==============================
        # 7) LOGGING (nếu is_evaluate)
        # ==============================
        if self.is_evaluate:
            if self.traffic_metrics:
                m = self.traffic_metrics.get_summary()
                
                if terminated:
                    print(f"\n🏁 Episode finished - Total Reward: {self.total_reward:.2f}")
                    self.traffic_metrics.print_summary(f"RL-{self.algo_name.upper()}", m)
                    self.traffic_metrics.save_data_to_csv(filename=f"results/single_inter/{self.algo_name}.csv")
                else:
                    current_phase = self.current_phase_index
                    steps_in_phase = int(self.time_in_phase / self.step_length)
                    
                    # print(f"{self.total_step:<10} | {steps_in_phase:<12} | {current_phase:<10} | "
                    #       f"{m['arrived_vehicles']:<12} | {m['average_waiting_time']:<10.2f}s | {reward:<10.2f}")

        # ==============================
        # 8) INFO DICT (CRITICAL for Dashboard)
        # ==============================
        info = {
            "simulation_time": self.simulation_time,
            "sim_time": self.simulation_time,
            "total_waiting_time": self.total_waiting_time,
            "max_waiting_time": self.max_waiting_time,
            "total_halting": self.total_halting,
            "current_phase": self.current_phase_index,
            "phase_changed": phase_changed,
            "time_in_phase": self.time_in_phase,
        }

        return obs, reward, terminated, truncated, info

    # --------------------------------------------

    def render(self):
        # SUMO-GUI tự lo rồi
        pass

    def close(self):
        # Lưu metrics cuối cùng nếu đang evaluate
        if self.is_evaluate and self.traffic_metrics:
            try:
                m = self.traffic_metrics.get_summary()
                self.traffic_metrics.print_summary(f"RL-{self.algo_name.upper()}", m)
                self.traffic_metrics.save_data_to_csv(filename=f"results/{self.algo_name}.csv")
            except:
                pass
        
        self._close_sumo()