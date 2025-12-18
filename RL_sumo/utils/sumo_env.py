import gymnasium as gym
from gymnasium import spaces
import numpy as np
import traci
import os
import sys
import subprocess
import time
import random 
import socket
from collections import deque
import json 
# Đầu file sumo_env.py
from .stuck_vehicle_handler import StuckVehicleHandler
from .WaitingTimeManager import WaitingTimeManager
from .TrafficMetrics import TrafficMetrics
from .scene_generator import _generate_random_scenarios


# --- (Hãy đảm bảo biến môi trường SUMO_HOME đã được thiết lập) ---
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Vui lòng khai báo biến môi trường 'SUMO_HOME'")
# -----------------------------------------------------------------


class Sumo(gym.Env):
    """
    Môi trường Gym cân bằng cho ngã tư - FIXED VERSION
    
    ### Cải tiến:
    1. Reward function đơn giản, không mâu thuẫn
    2. Penalty rõ ràng cho việc đổi đèn liên tục
    3. Observation chuẩn hóa động (không clip)
    4. Sử dụng delta metrics để đánh giá improvement
    """
    
    def __init__(self, sumocfg_path, 
                 tls_id="clusterJ25_J26_J27_J28", 
                 gui=False, 
                 is_test = False, 
                 port_seed=0, 
                 clustering = False, 
                 log_each_step =False, 
                 period_start_at = 0, 
                 random = True,
                 weight_for_scenes = None,
                 base_line_test = False,
                 is_evaluate = False,
                 algo_name = None):
        super().__init__()
        
        self.algo_name = algo_name
        if base_line_test:
            self.algo_name = "baseline"

        if not self.algo_name:
            self.algo_name = "default"

        self.base_line_test = base_line_test
        self.random = random
        self.weight_for_scenes = weight_for_scenes
        self.clustering = clustering
        self.num_episode = 0
        self.default_scenario_repeat = 5 + period_start_at # Số lần lặp lại mỗi kịch bản
        self.scenario_repeat = self.default_scenario_repeat
        self.scenario_repeat_record = 0
        self.log_each_step = log_each_step 
        self.is_test = is_test
        config = self.load_json("env_config.json")

        self.scenarios = config["traffic_scenarios"]

        self.is_evaluate = is_evaluate
        self.full_scenarios = []
        index = 0
        for scenario in self.scenarios.values():
            self.full_scenarios.extend(scenario)


        self.last_scenarios_use = []
        self.phases = config["phases"]

        self.Yellow_phase_duration = config.get("Yellow_phase_duration", 5)
        self.Green_start_time = config.get("Green_start_time", 5)
        self.Green_keeping_time = config.get("Green_keeping_time", 5)
        self.Simulation_max_time = config.get("Simulation_max_time", 3600)

        self.Green_duration = [phase['light_length'] for phase in self.phases] if base_line_test else [self.Green_start_time]*3

        self.branches_fr_config = config["branchs"]
        self.branches = [{key: value['lanes']} for key, value in self.branches_fr_config.items()]
        self.LANE_COUNTS = [b['num_lanes'] for b in self.branches_fr_config.values()]

 

        #  THÊM: Khởi tạo stuck vehicle handler
        self.stuck_handler = StuckVehicleHandler(
        stuck_threshold=10.0,    # Xe chờ > 30s = kẹt
        check_interval=10.0,      # Kiểm tra mỗi 10s
        step_length=self.Green_keeping_time
        )

        self.traffic_metrics = TrafficMetrics()

        self.sumocfg_path = config.get("sumocfg_path", sumocfg_path)
        self.tls_id = tls_id
        self.port_seed = port_seed
        self.seed = None
        
        # Đường dẫn SUMO
        SUMO_BIN_PATH = r"C:\Program Files (x86)\Eclipse\Sumo\bin" 
        if gui:
            self.sumo_binary = os.path.join(SUMO_BIN_PATH, "sumo-gui.exe")
        else:
            self.sumo_binary = os.path.join(SUMO_BIN_PATH, "sumo.exe")
            
        
        # Pha đèn
        self.green_phases = [phase['state'] for phase in self.phases]
        self.yellow_phases = [self._create_yellow_phase(s) for s in self.green_phases]
        
        self.num_phases = len(self.green_phases)
        self.current_phase_index = 0
        self.last_phase_change_time = 0
        self.phase_change_count = 0  # ← THÊM: Đếm số lần đổi đèn
        
        # Action space
        self.action_space = spaces.Discrete(self.num_phases)
        
        self.scenario_chosen_index = None
        # Tracking cho observation mới
        
        # self.default_phase_durations = #
        self.phase_durations =   [0.0, 0.0, 0.0] # Tổng thời gian mỗi phase đã chạy
        self.phase_step_counts = [0, 0, 0]      # Số lần kích hoạt mỗi phase
        self.previous_phase = 0                  # Phase trước đó
        self.steps_since_change = 0              # Steps từ lần đổi gần nhất
        
        # Lịch sử metrics (để tính delta/trend)
        self.metrics_history = deque(maxlen=5)  # Lưu 5 steps gần nhất
        self.last_step_metrics = {
            'waiting_time': 0.0,
            'vehicles': 0,
            'halting': 0,
        }


        self.history_length = 3  # Lưu 5 bước gần nhất

        # Lịch sử phase decisions
        self.phase_history = deque(maxlen=self.history_length)  # [phase_idx, ...]
        self.action_history = deque(maxlen=self.history_length)  # [action, ...]

        # Lịch sử metrics per phase
        self.phase_metrics_history = {
            0: deque(maxlen=self.history_length),  # [{vehicles, throughput, waiting}, ...]
            1: deque(maxlen=self.history_length),
            2: deque(maxlen=self.history_length)
        }

        # Lịch sử reward components
        self.reward_component_history = deque(maxlen=self.history_length)

        # Lịch sử phase effectiveness (đo bằng throughput khi active)
        self.phase_effectiveness = {0: [], 1: [], 2: []}  # Unlimited length cho trend

        print("✅ SumoEnv với lịch sử quan sát (history_length=5)")

        self.last_phase_index = 0

        # Tracking cho reward
        self.last_metrics = {
            'total_waiting_time': 0.0,
            'total_vehicles': 0,
            'main_halting': 0,
            'side_halting': 0,
            'side_wait_time': 0.0,
        }
        self.last_action = 0  # ← THÊM: Lưu action trước đó
        
        self.sumo_process = None
        # Tracking flow metrics (cần thiết cho features 50-57)
        self.last_branch_vehicle_counts = [0] * 6  # 6 branches
        self.last_measurement_time = 0.0

        # ============================================================================
        # CẬP NHẬT OBSERVATION SPACE
        # Thay dòng: self.observation_space = spaces.Box(low=0, high=np.inf, shape=(50,), dtype=np.float32)
        # Bằng:
        # ============================================================================

        # OBSERVATION SPACE: 32 features )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf, 
            shape=(153,),  # 71 + 40
            dtype=np.float32
        )

        self.empty_phase_count = 0
        self.current_scenarios_spawn_rate = None
        self.scenarios_spawn_rate = None

        self.waiting_manager = WaitingTimeManager([list(branch.values())[0] for branch in self.branches])

        self.last_obs_vehicle_ids = set()
        self.last_obs_vehicle_details = []
        self.num_step_in_phase = {0: 0, 1: 0, 2: 0}
        self.scenario_index = period_start_at
        self.scene_index = 0
        
        self.apply_phase_last_time = {0: 0.0, 1: 0.0, 2: 0.0}

        self.total_step = 0 
        self.total_reward = 0
        print("✅ SumoEnv khởi tạo với observation space: 153 features (có flow metrics)")
        

    def load_json(self, file_name="env_config.json", file_dir = None):
        """Load cấu hình kịch bản từ file JSON"""
        if file_dir is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            config_path = os.path.join(base_dir, file_name)
        else:
            config_path = file_dir

        with open(config_path, "r") as f:
            config = json.load(f)

        return config
    
    def _start_sumo(self):
        """Khởi động SUMO với port tự động"""
        #base = 10000 + (self.port_seed * 50 if hasattr(self, "port_seed") else 0)
        self.port = find_free_port(self.port_seed)

        # Kiểm tra file cấu hình tồn tại
        if not os.path.exists(self.sumocfg_path):
            raise FileNotFoundError(f"❌ File SUMO config không tồn tại: {self.sumocfg_path}")

        # Lấy thư mục chứa file config để resolve các đường dẫn tương đối
        config_dir = os.path.dirname(os.path.abspath(self.sumocfg_path))
        
        # Chọn scenario (nếu có cấu hình)


        self.scenario_use, self.scenario_chosen_index = self.choice_scenario() 

        if self.is_test:
            istest = "false"
        else:
            istest = "true"
        
        sumo_cmd = [
            self.sumo_binary,
            "-c", self.sumocfg_path,
            "--remote-port", str(self.port),
            "--no-warnings", "true",
            "--no-step-log", "true",
            "--time-to-teleport", "200",
            "--collision.action", "warn",
            "--start", "true",
            "--quit-on-end", 'false',
        ]
        
        self.vehicle_detail = [] 
        
        route_file = self.scenario_use[self.scenario_chosen_index]['route_file']
        
        # Chuyển đường dẫn tương đối thành tuyệt đối
        if not os.path.isabs(route_file):
            route_file = os.path.join(config_dir, route_file)
        
        if os.path.exists(route_file) and not self.is_test:
            sumo_cmd.extend(["--route-files", route_file])
            print(f"   📄 Route file: {route_file}")
        else:
            print(f"   ⚠️ Route file không tồn tại: {route_file}")
            print(f"   → Sử dụng route mặc định trong .sumocfg")
        
        if self.seed is not None:
            sumo_cmd.extend(["--seed", str(self.seed)])
        
        print(f"🔧 Khởi động SUMO trên port {self.port}...")
        print(f"   📁 Config: {self.sumocfg_path}")
        
        # Không ẩn output để debug
        self.sumo_process = subprocess.Popen(
            sumo_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        # Đợi SUMO khởi động hoàn tất
        time.sleep(3)
        
        # Kiểm tra SUMO có chạy không
        if self.sumo_process.poll() is not None:
            stdout, stderr = self.sumo_process.communicate(timeout=1)
            raise RuntimeError(
                f"❌ SUMO đã thoát trước khi kết nối:\n"
                f"STDOUT: {stdout}\n"
                f"STDERR: {stderr}"
            )
        
        max_retries = 15
        for retry in range(max_retries):
            try:
                # FIX: Đóng connection cũ trước khi tạo mới
                try:
                    if traci.isLoaded():
                        print("close 1")
                        traci.close(False)
                except:
                    pass
                
                # Sử dụng label duy nhất cho mỗi port
                label = f"sumo_{self.port}"
                print(f"   🔌 Kết nối TraCI... with port {self.port} and label {label}")
                traci.init(self.port, label=label)
                print(f"✅ Kết nối TraCI thành công (port {self.port})")
                time.sleep(1.0)
                return
                
            except traci.exceptions.TraCIException as e:
                if "already active" in str(e):
                    # Thử đóng connection cũ
                    try:
                        print("close 2")
                        traci.close(False)
                        time.sleep(1.0)
                    except:
                        pass
                
                if retry < max_retries - 1:
                    print(f"⏳ Đang thử kết nối lần {retry + 1}/{max_retries}...")
                    time.sleep(1.5)
                else:
                    # Lấy output từ SUMO để debug
                    try:
                        stdout, stderr = self.sumo_process.communicate(timeout=1)
                        error_msg = f"SUMO Output:\n{stdout}\n{stderr}"
                    except:
                        error_msg = "Không thể lấy output từ SUMO"
                    
                    raise RuntimeError(
                        f"❌ Không thể kết nối TraCI sau {max_retries} lần thử:\n"
                        f"Lỗi: {e}\n"
                        f"{error_msg}"
                    )
                

    def reset(self, seed=None, options=None):
        """Reset môi trường"""
        super().reset(seed=seed)

        try:
            if traci.isLoaded():
                print("close 3")
                traci.close(False)
        except:
            pass

        try:
            if hasattr(self, "sumo_process") and self.sumo_process:
                self.sumo_process.kill()
                self.sumo_process.wait(timeout=5)
                self.sumo_process = None
        except:
            pass


        time.sleep(1.0)
        self.num_episode += 1
        self._start_sumo()
        time.sleep(1.0)
        # Đặt pha ban đầu
        try:
            traci.trafficlight.setRedYellowGreenState(self.tls_id, self.green_phases[0])
            self.current_phase_index = 0
            self.last_phase_change_time = traci.simulation.getTime()
            self.phase_change_count = 0  # ← RESET counter
        except traci.exceptions.FatalTraCIError as e:
            raise RuntimeError(f"TraCI không sẵn sàng: {e}")

        self._run_sim_steps(self.Green_start_time)

        # Reset metrics
        self.last_metrics = {
            'total_waiting_time': 0.0,
            'total_vehicles': 0,
            'main_halting': 0,
            'side_halting': 0,
            'side_wait_time': 0.0,
        }

                # Reset flow tracking
        self.last_branch_vehicle_counts = [0] * 6  # Reset về 0 cho tất cả 6 branches
        self.last_measurement_time = traci.simulation.getTime()
        

        print("🔄 Flow metrics tracking reset")

        self.last_action = 0  # ← RESET

        # Reset history tracking
        self.phase_history.clear()
        self.action_history.clear()
        for phase_idx in range(3):
            self.phase_metrics_history[phase_idx].clear()
        self.reward_component_history.clear()
        self.phase_effectiveness = {0: [], 1: [], 2: []}

        print("🔄 History tracking reset")


        # Reset tracking
 
        self.phase_durations = [0.0, 0.0, 0.0]
        self.phase_step_counts = [0, 0, 0]
        self.previous_phase = 0
        self.steps_since_change = 0
        self.metrics_history.clear()
        self.last_step_metrics = {
            'waiting_time': 0.0,
            'vehicles': 0,
            'halting': 0,
        }
        self.waiting_manager.reset()
        self.scenario_name = None
        self.vehicle_detail = self._get_vehicle_detail()
        obs = self._get_state()
        
        if self.is_evaluate:
            print("-"*66)
            print(f"\n{'Step':<10} | {'Keep (steps)':<12} | {'Phase':<10} | {'Completed':<12} | {'Avg Wait':<12}| {'Reward':<10}")
        return obs, {}

    def step(self, action):
        """Thực hiện một bước"""
        self.total_step += 1
        #print("step running")
        MIN_KEEP_STEPS = 2  # 15s. Lúc này step_since_change chưa kịp update nên sẽ lấy số step của phase trước đó vd 99, sau đó mới lên 0, 1. Mà phase đầu này là phase change nên cũng k cần check
        
        penalty_invalid = False # Khởi tạo penalty
        # Kiểm tra luật 15s
        # if self.steps_since_change < MIN_KEEP_STEPS:
        #     # Nếu Agent cố tình chọn hành động khác pha hiện tại
        #     if action != self.current_phase_index:
        #         action = self.current_phase_index # Cưỡng chế sửa lại
        #         penalty_invalid = True            # <--- PHẠT NHẸ TẠI ĐÂY
        #         # (Đủ để nó biết là sai, nhưng không quá lớn để nó sợ hãi)

        if self.base_line_test:
            new_phase_index = (self.current_phase_index + 1) % self.num_phases
        else:
            new_phase_index = action

        current_time = traci.simulation.getTime()
        time_in_phase = current_time - self.last_phase_change_time
        
        # Kiểm tra có đổi phase không
        phase_changed = (new_phase_index != self.current_phase_index)
        
        # ← CHECK: SUMO còn hoạt động không?
        try:
            if not traci.isLoaded():
                print("❌ SUMO not connected at step start")
                return (np.zeros(153, dtype=np.float32), -1000.0, True, True, 
                    {"error": "no_connection", "simulation_time": 0})
            
            current_time = traci.simulation.getTime()
            
            # CHECK: Còn xe không?
            min_expected = traci.simulation.getMinExpectedNumber()
            if self.is_evaluate:
                m = self.traffic_metrics.get_summary()

                
            if min_expected == 0:
                #m = self.traffic_metrics.get_summary()
                if self.is_evaluate:
                    print(f"\n🏁 Episode finished - Total Reward: {self.total_reward:.2f}")
                    self.traffic_metrics.print_summary(f"RL-{self.algo_name.upper()}", m)
                    self.traffic_metrics.save_data_to_csv(filename=f"results/{self.algo_name}.csv")

                print(f"✅ No more vehicles, ending episode at t={current_time:.1f}s")
                self.vehicle_detail = self._get_vehicle_detail()
                obs = self._get_state(phase_changed)
                return (obs, 0.0, True, False, 
                    {"simulation_time": current_time, "reason": "no_vehicles"})
                
        except Exception as e:
            print(f"❌ Error checking SUMO state: {e}")
            return (np.zeros(153, dtype=np.float32), -1000.0, True, True, 
                {"error": "check_failed", "simulation_time": 0})


        # Thực thi hành động
        try:
            if not phase_changed:
                self._run_sim_steps(self.Green_keeping_time)
            else:
                
                self.apply_phase_last_time[self.current_phase_index] = current_time
                self.phase_change_count += 1
                
                traci.trafficlight.setRedYellowGreenState(
                    self.tls_id, self.yellow_phases[self.current_phase_index])
                self._run_sim_steps(self.Yellow_phase_duration)
                
                self.current_phase_index = new_phase_index
                traci.trafficlight.setRedYellowGreenState(
                    self.tls_id, self.green_phases[self.current_phase_index])
                self.last_phase_change_time = traci.simulation.getTime()
                phase = self.Green_duration[self.current_phase_index]
                #print("phase: ", phase)
                self._run_sim_steps(phase)
                self.phase_durations[self.current_phase_index] = 0.0
                
        except Exception as e:
            print(f"❌ Error during simulation steps: {e}")
            # SUMO đã die → end episode
            return (np.zeros(153, dtype=np.float32), -500.0, True, False, 
                {"error": "simulation_failed", "simulation_time": current_time})
        

        


        # ← CHECK LẠI: SUMO còn sống sau khi chạy steps không?
        try:
            if not traci.isLoaded():
                print("⚠️ SUMO disconnected after simulation steps")
                self.vehicle_detail = self._get_vehicle_detail()
                return (self._get_state(phase_changed), 0.0, True, False, 
                    {"simulation_time": current_time, "reason": "disconnected"})
            
            sim_time = traci.simulation.getTime()
            min_expected = traci.simulation.getMinExpectedNumber()
            #print("min_expected: ", min_expected)
            try:
                num_vehs_in_obs = self.vehicle_detail[0]['vehicles']
            except:
                num_vehs_in_obs = 1
            #print("num_vehs_in_obs: ", num_vehs_in_obs)
            # Done conditions
            if sim_time > 300 and min_expected <= 0 and num_vehs_in_obs == 0:
                
                done = True
                print(f"✅ Network empty at t={traci.simulation.getTime()}. Ending episode.")
            elif sim_time > self.Simulation_max_time:
                done = True
                print(f"⏰ Episode done: Timeout at t={sim_time:.1f}s")
            else:
                done = False
                
        except:
            # Không get được info → SUMO đã die
            print("⚠️ SUMO disconnected, ending episode gracefully")
            done = True
            sim_time = current_time
    

        truncated = False
        
        self.phase_step_counts[action] += 1
        if phase_changed:
            self.num_step_last_action = self.steps_since_change
            self.steps_since_change = 0

        else:
            self.steps_since_change += 1  

        

        try:
            self.vehicle_detail = self._get_vehicle_detail()
            observation = self._get_state(phase_changed)
            reward = self._calculate_reward(phase_changed, time_in_phase, done, penalty_invalid )
        except Exception as e:
            print(f"⚠️ Error getting state/reward: {e}")
            observation = np.zeros(32, dtype=np.float32)
            reward = -500.0
        info = {
            "simulation_time": sim_time,
            "phase_changes": self.phase_change_count,
            "time_in_phase": time_in_phase,
            "phase_changed": phase_changed,
        }
    
        
        if self.is_evaluate:

            self.traffic_metrics.sample_interval = 1
            self.traffic_metrics.update(reward)
            m = self.traffic_metrics.get_summary()
            #print(done)
            if done: 
                #m = self.traffic_metrics.get_summary()
                print(f"\n🏁 Episode finished - Total Reward: {reward:.2f}")
                self.traffic_metrics.print_summary(f"RL-{self.algo_name.upper()}", m)
                self.traffic_metrics.save_data_to_csv(filename=f"results/{self.algo_name}.csv")
            else:
                
                current_phase = self.current_phase_index
                print(f"{self.total_step:<10} | {self.steps_since_change:<12} | {current_phase:<10} | {m['arrived_vehicles']:<12} | "
                f"{m['average_waiting_time']:<10.2f}s | {reward:<10.2f}")
        
        try:
            current_time = traci.simulation.getTime() if traci.isLoaded() else sim_time
            time_in_phase = current_time - self.last_phase_change_time
            self.phase_durations[self.current_phase_index] = time_in_phase
            self.previous_phase = self.current_phase_index
            self.last_action = action
        except:
            pass  # Ignore tracking errors when SUMO is dead

        
        



        # ============================================================================
        # UPDATE HISTORY TRACKING
        # ============================================================================
        try:
            # Record phase và action
            
            self.phase_history.append(self.current_phase_index)
            self.action_history.append(action)
            
            # Record metrics per phase (từ reward calculation)
            for phase_idx in range(3):
                throughput = self.phase_throughput.get(phase_idx, 0) if hasattr(self, 'phase_throughput') else 0
                waiting = self.phase_vehicle_max_waiting.get(phase_idx, 0.0) if hasattr(self, 'phase_vehicle_max_waiting') else 0.0
                vehicles = self.phase_total_vehicles.get(phase_idx, 0) if hasattr(self, 'phase_total_vehicles') else 0  # ← SỬA
                
                self.phase_metrics_history[phase_idx].append({
                    'throughput': throughput,
                    'waiting': waiting,
                    'vehicles': vehicles
                })
            
            # Record reward components
            self.reward_component_history.append({
                'total': reward,
                'throughput': getattr(self, 'reward_throughput_value', 0),
                'waiting': getattr(self, 'reward_waiting_value', 0),
                'stability': getattr(self, 'reward_stability_value', 0)
            })
            
            # Update phase effectiveness (long-term)
            if self.current_phase_index == action:  # Phase được keep
                if hasattr(self, 'phase_throughput'):
                    throughput = self.phase_throughput.get(self.current_phase_index, 0)
                    self.phase_effectiveness[self.current_phase_index].append(throughput)
                    
                    # Giữ tối đa 100 records
                    if len(self.phase_effectiveness[self.current_phase_index]) > 100:
                        self.phase_effectiveness[self.current_phase_index].pop(0)
            
        except Exception as e:
            print(f"⚠️ Error updating history: {e}")

        self.total_reward += 0
        
        return observation, reward, done, truncated, info

    def _run_sim_steps(self, duration_sec):
        """
        Chạy simulation với error handling
        """
        try:
            step_length = traci.simulation.getDeltaT()
        except:
            step_length = 1.0
        if step_length <= 0:
            step_length = 1.0
        
        num_steps = max(1, int(duration_sec / step_length))

        for step_idx in range(num_steps):
            try:
                
                

                # ← CHECK 1: SUMO còn sống không?
                if not traci.isLoaded():
                    print(f"⚠️ SUMO connection lost at step {step_idx}")
                    return  # Exit gracefully
                
                # ← CHECK 2: Còn xe không?
                try:
                    min_expected = traci.simulation.getMinExpectedNumber()
                    if self.is_evaluate:
                        m = self.traffic_metrics.get_summary()

                
                    if min_expected == 0:
                        
                        if self.is_evaluate:
                            print(f"\n🏁 Episode finished - Total Reward: {self.total_reward:.2f}")
                            self.traffic_metrics.print_summary(f"RL-{self.algo_name.upper()}", m)
                            self.traffic_metrics.save_data_to_csv(filename=f"results/{self.algo_name}.csv")
                        print(f"✅ No more vehicles expected, ending simulation")
                        return  # Exit gracefully
                except:
                    # Không lấy được info → có thể SUMO đã tắt
                    print(f"⚠️ Cannot check vehicle count at step {step_idx}")
                    return
                
                # ← STEP: Chạy simulation
                traci.simulation.step()
                
                # Stuck vehicle handling
                current_time = traci.simulation.getTime()
                if self.stuck_handler.should_check(current_time):
                    stuck_result = self.stuck_handler.handle_all_stuck_vehicles(
                        strategy="remove_only"
                    )
                    if stuck_result['found'] > 0:
                        print(f"  ⚠️ t={current_time:.1f}s: Handled {stuck_result['found']} stuck vehicles")

            except traci.exceptions.FatalTraCIError as e:
                print(f"❌ SUMO disconnected: {e}")
                print(f"   Likely reason: All vehicles processed or simulation ended")
                return  # Exit gracefully
                
            except traci.exceptions.TraCIException as e:
                print(f"❌ TraCI error at step {step_idx}: {e}")
                return
                
            except Exception as e:
                print(f"❌ Unexpected error at step {step_idx}: {e}")
                import traceback
                traceback.print_exc()
                return
            

    def close(self):
        try:
            if traci.isLoaded():
                print("close 4")
                traci.close(False)
        except:
            pass
        try:
            if hasattr(self, "sumo_process") and self.sumo_process:
                self.sumo_process.kill()
                self.sumo_process = None
        except:
            pass

    def _create_yellow_phase(self, green_phase_state):
        """Tạo pha vàng từ pha xanh"""
        return "".join(['y' if c.lower() == 'g' else c for c in green_phase_state])
        

def find_free_port(base_port=10000, max_search=200):
    """Tìm port trống"""
    port = base_port
    while port < base_port + max_search:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("", port))
                return port
            except OSError:
                port += 1
    raise RuntimeError(f"Không tìm thấy port trống từ {base_port}")

class Col:
    CYAN = '\033[32m'
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BOLD = '\033[1m'
    RESET = '\033[0m'