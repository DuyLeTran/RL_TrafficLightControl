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
import socket
from contextlib import closing
import asyncio


# --- (Hãy đảm bảo biến môi trường SUMO_HOME đã được thiết lập) ---
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Vui lòng khai báo biến môi trường 'SUMO_HOME'")
# -----------------------------------------------------------------


class SumoEnv(gym.Env):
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
                 algo_name = None,
                 route_dir = None):
        
        super().__init__()
        
        self.algo_name = algo_name
        if base_line_test:
            self.algo_name = "baseline"

        if not self.algo_name:
            self.algo_name = "default"


        self.route_dir = route_dir
        self.base_line_test = base_line_test
        self.random = random
        self.weight_for_scenes = weight_for_scenes
        self.clustering = clustering
        self.num_episode = 0
        self.default_scenario_repeat = 10 + period_start_at # Số lần lặp lại mỗi kịch bản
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

        self.phase_cycle = None
        if base_line_test:
            self.phase_cycle = []
            for phase in self.phases:
                num_current_phase = phase['light_length'] // self.Green_start_time
                phase_idx = int(phase["name"].split("_")[0])
                self.phase_cycle.extend([phase_idx]*num_current_phase)

        print(self.phase_cycle)
        self.Green_duration = [self.Green_start_time]*3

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
        self.steps_last_step_phase = 1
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


    def choice_scenario(self):
        # 1. XỬ LÝ TEST MODE
        if self.is_test:
            # Lấy tập cuối, bài cuối
            group_keys = list(self.scenarios.keys())
            last_group = self.scenarios[group_keys[-1]]
            return [last_group[-1]], 0

        # Danh sách các nhóm kịch bản được phép dùng hiện tại (List of Lists)
        available_groups = [] 
        group_weights = []

        # 2. XÁC ĐỊNH CÁC NHÓM ĐƯỢC PHÉP DÙNG (CURRICULUM)
        if self.clustering:
            # Logic chuyển bài
            current_group_data = self.scenarios[str(self.scenario_index)]
            if not random:
                if self.scene_index >= len(current_group_data):
                    self.scene_index = 0
                    self.scenario_index += 1 # Mở khóa tập tiếp theo
            else: 
                if self.scenario_repeat_record > self.scenario_repeat:
                    self.scenario_index += 1
                    self.scenario_repeat = self.default_scenario_repeat + self.scenario_index 
                    self.scenario_repeat_record = 0
                    

            # Kiểm tra nếu đã học hết tất cả các tập -> Chuyển sang Random toàn bộ
            if self.scenario_index >= len(self.scenarios):
                self.random = True
                self.clustering = False # Tắt chế độ clustering
            
            # --- LOGIC CỘNG DỒN TẬP (ACCUMULATE) ---
            # Lấy tất cả các tập từ 0 đến scenario_index hiện tại
            # Ví dụ: scenario_index = 2 (đang ở tập 3), thì lấy tập 0, 1, 2
            
            # Reset available_groups
            available_groups = []
            
            # Lấy danh sách key đã sort để đảm bảo thứ tự 0, 1, 2...
            all_keys = sorted(list(self.scenarios.keys()), key=lambda x: int(x))
            
            # Nếu đang random toàn bộ thì lấy hết, nếu đang clustering thì lấy đến index hiện tại
            max_index = self.scenario_index + 1
            
            # Gom các nhóm vào list
            for i in range(max_index):
                if i < len(all_keys):
                    key = all_keys[i]
                    available_groups.append(self.scenarios[key])

        else:
            # Nếu không clustering (mặc định), lấy tất cả các nhóm
            for key in sorted(self.scenarios.keys(), key=lambda x: int(x)):
                available_groups.append(self.scenarios[key])


        # 3. TÍNH TRỌNG SỐ CHO CÁC NHÓM (GEOMETRIC WEIGHTS)
        # Mục tiêu: Nhóm mới nhất (cuối list) có trọng số cao nhất
        num_groups = len(available_groups)
        
        

        if num_groups > 0:
            if self.weight_for_scenes:
                # Fallback nếu không có group nào (không nên xảy ra)
                available_groups = [value for value in self.scenarios.values()]
                group_weights = self.weight_for_scenes
            else:
                weight_need_divide = 1.0
                weight_for_cluster = 0.5 #len(all_keys)/(len(available_groups) + len(all_keys) - 1) # 1 -> 0.75 -> 0.6 -> 0.5
                group_weights = []

                for i in range(num_groups):
                    # Nếu là phần tử cuối cùng (cũ nhất trong vòng lặp ngược hoặc mới nhất tùy cách append)
                    # Logic của bạn: Tính xuôi rồi reverse
                    if i == num_groups - 1:
                        current_weight = weight_need_divide # Lấy nốt phần còn lại
                    else:
                        current_weight = weight_need_divide * weight_for_cluster
                        weight_need_divide -= current_weight
                    
                    group_weights.append(current_weight)
                
                # Đảo ngược để tập mới nhất (ở cuối list available_groups) nhận trọng số lớn nhất
                # Ví dụ 3 tập: [0.16, 0.24, 0.6] -> Tập index 2 có 60% cơ hội
                group_weights.reverse()
        else:
            available_groups = self.full_scenarios
            group_weights = [1]

        # 4. CHỌN NHÓM & KỊCH BẢN
        chosen_scenario_index = 0
        current_scenario_list = [] # List kịch bản của nhóm được chọn

        if self.random:
            # A. CHỌN NHÓM (GROUP) DỰA TRÊN TRỌNG SỐ
            if len(available_groups) > 0:
                # Chọn ra 1 list kịch bản từ available_groups
                print(group_weights)
                current_scenario_list = random.choices(
                    available_groups, 
                    weights=group_weights, 
                    k=1
                )[0]
            
            # B. CHỌN KỊCH BẢN (SCENARIO) TRONG NHÓM ĐÓ (Dựa trên flow_multiplier)
            # (Logic này giữ nguyên như cũ của bạn)
            if self.last_scenarios_use is None or self.last_scenarios_use != current_scenario_list:
                total_rate = sum(s["flow_multiplier"] for s in current_scenario_list)
                self.scenarios_spawn_rate = [s["flow_multiplier"] / total_rate for s in current_scenario_list]
                self.current_scenarios_spawn_rate = self.scenarios_spawn_rate.copy()
                self.scenario_repeat_record = 0

            chosen_scenario_index = random.choices(
                list(range(len(current_scenario_list))), 
                weights=self.current_scenarios_spawn_rate, 
                k=1
            )[0]
            

            self.current_scenarios_spawn_rate[chosen_scenario_index] = 0
            self.current_scenarios_spawn_rate = self.scenarios_spawn_rate.copy()
            self.scenario_repeat_record += 1

        else:
            # LOGIC TUẦN TỰ (Sequential)
            # Nếu chạy tuần tự, ta chỉ quan tâm nhóm hiện tại (nhóm mới nhất)
            # Hoặc logic của bạn muốn chạy tuần tự qua tất cả các nhóm đã mở?
            # Tạm thời để logic: Chạy tuần tự trong nhóm MỚI NHẤT
            current_scenario_list = available_groups[-1] # Lấy nhóm cuối cùng
            
            chosen_scenario_index = self.scene_index % len(current_scenario_list)
            
            self.scenario_repeat_record += 1
            if self.scenario_repeat_record > self.scenario_repeat:
                self.scene_index += 1
                self.scenario_repeat_record = 0
        
        # Lưu trạng thái
        self.last_scenarios_use = current_scenario_list
        
        print(f"  → Chosen Group Index: {len(available_groups)-1} | Scenario Index: {chosen_scenario_index}")
        
        return current_scenario_list, chosen_scenario_index
    
    def _start_sumo(self):
        """Khởi động SUMO với port tự động và Label riêng biệt"""
        self.port = find_free_port(self.port_seed)
        
        # 1. Đặt tên Label duy nhất (Ví dụ: sumo_53840)
        self.label = f"sumo_{self.port}"

        # Kiểm tra file cấu hình
        if not os.path.exists(self.sumocfg_path):
            raise FileNotFoundError(f"❌ File SUMO config không tồn tại: {self.sumocfg_path}")

        # Cấu hình lệnh chạy
        sumo_cmd = [
            self.sumo_binary,
            "-c", self.sumocfg_path,
            "--remote-port", str(self.port),
            "--no-warnings", "true",
            "--no-step-log", "true",
            "--time-to-teleport", "200",
            "--collision.action", "warn",
            "--start", "true",
            "--quit-on-end", str(not self.is_test), # Quan trọng: Không để SUMO tự tắt
        ]

        # Logic set vị trí cửa sổ cho Dashboard so sánh
        window_pos = "0,0"
        window_size = "800,800"
        if self.base_line_test:
            window_pos = "0,0"      # Baseline bên trái
        else:
            window_pos = "810,0"    # AI bên phải (nếu chạy song song)
            
        sumo_cmd.extend(["--window-pos", window_pos, "--window-size", window_size])
        
        # Xử lý Route file
        config_dir = os.path.dirname(os.path.abspath(self.sumocfg_path))
        if self.route_dir:
            route_file = self.route_dir
        else:
            self.scenario_use, self.scenario_chosen_index = self.choice_scenario() 
            route_file = self.scenario_use[self.scenario_chosen_index]['route_file']
        
        if not os.path.isabs(route_file):
            route_file = os.path.join(config_dir, route_file)
            
        if os.path.exists(route_file) and not self.is_test:
            sumo_cmd.extend(["--route-files", route_file])

        if self.seed is not None:
            sumo_cmd.extend(["--seed", str(self.seed)])
        
        # Khởi chạy Process SUMO
        print(f"🔧 [Label: {self.label}] Khởi động SUMO trên port {self.port}...")
        self.sumo_process = subprocess.Popen(
            sumo_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        time.sleep(2) # Đợi SUMO lên hình
        
        # Thử kết nối TraCI
        max_retries = 15
        for retry in range(max_retries):
            try:
                # --- ĐOẠN SỬA QUAN TRỌNG ---
                # Tuyệt đối KHÔNG gọi traci.close() ở đây!
                # Chỉ init kết nối mới với label riêng.
                
                print(f"   🔌 [{self.label}] Đang kết nối TraCI...")
                traci.init(self.port, label=self.label)
                traci.switch(self.label) # Chuyển quyền điều khiển sang cửa sổ này
                
                print(f"✅ [{self.label}] Kết nối thành công!")
                time.sleep(0.5)
                return
                
            except traci.exceptions.TraCIException as e:
                time.sleep(1)
        
        raise RuntimeError(f"❌ Không thể kết nối tới {self.label} sau {max_retries} lần thử.")
            
                

    def reset(self, seed=None, options=None):
        """Reset môi trường - FIXED for Dual Environment"""
        super().reset(seed=seed)
        
        # === BƯỚC 1: ĐÓNG CONNECTION CŨ CỦA CHÍNH NÓ (KHÔNG ĐỤNG VÀO CONNECTION KHÁC) ===
        try:
            # Chỉ đóng connection của chính env này (theo label)
            if hasattr(self, 'label'):
                print(f"🔄 Closing connection: {self.label}")
                conn = traci.getConnection(self.label)
                if conn:
                    conn.close()
                    print(f"✅ Closed {self.label}")
        except Exception as e:
            print(f"⚠️ Error closing old connection: {e}")

        # === BƯỚC 2: KILL PROCESS CŨ ===
        try:
            if hasattr(self, "sumo_process") and self.sumo_process:
                print(f"🔄 Killing old SUMO process...")
                self.sumo_process.kill()
                self.sumo_process.wait(timeout=5)
                self.sumo_process = None
                print(f"✅ Old process killed")
        except Exception as e:
            print(f"⚠️ Error killing process: {e}")

        # Đợi cleanup hoàn tất
        time.sleep(1.0)
        
        # === BƯỚC 3: KHỞI ĐỘNG SUMO MỚI ===
        self.num_episode += 1
        print(f"\n{'='*60}")
        print(f"🔵 Episode {self.num_episode} - Starting new SUMO instance")
        print(f"{'='*60}")
        
        self._start_sumo()
        
        # Verify connection
        if hasattr(self, 'label'):
            try:
                traci.switch(self.label)
                print(f"✅ Reconnected to {self.label}")
            except Exception as e:
                raise RuntimeError(f"Failed to reconnect to {self.label}: {e}")
        
        time.sleep(1.0)
        
        # === BƯỚC 4: ĐẶT PHA BAN ĐẦU ===
        try:
            traci.trafficlight.setRedYellowGreenState(self.tls_id, self.green_phases[0])
            self.current_phase_index = 0
            self.last_phase_change_time = traci.simulation.getTime()
            self.phase_change_count = 0
            print(f"✅ Initial phase set: {self.current_phase_index}")
        except traci.exceptions.FatalTraCIError as e:
            raise RuntimeError(f"TraCI không sẵn sàng: {e}")
        
        # Run initial steps
        self.vehicle_detail = self._get_vehicle_detail()
        self._run_sim_steps(self.Green_start_time)

        # === BƯỚC 5: RESET METRICS ===
        self.last_metrics = {
            'total_waiting_time': 0.0,
            'total_vehicles': 0,
            'main_halting': 0,
            'side_halting': 0,
            'side_wait_time': 0.0,
        }

        self.last_branch_vehicle_counts = [0] * 6
        self.last_measurement_time = traci.simulation.getTime()
        
        print("🔄 Flow metrics tracking reset")

        self.last_action = 0

        # Reset history
        self.phase_history.clear()
        self.action_history.clear()
        for phase_idx in range(3):
            self.phase_metrics_history[phase_idx].clear()
        self.reward_component_history.clear()
        self.phase_effectiveness = {0: [], 1: [], 2: []}

        print("🔄 History tracking reset")

        # Reset other tracking
        self.phase_durations = [0.0, 0.0, 0.0]
        self.phase_step_counts = [0, 0, 0]
        self.previous_phase = 0
        self.steps_since_change = 0
        self.steps_last_step_phase = 1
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
        
        print(f"{'='*60}\n")
        return obs, {}


    def _run_sim_steps(self, duration_sec):
        """
        Chạy simulation với error handling và kiểm tra điều kiện dừng sớm.
        Trả về True nếu simulation nên dừng (hết xe), False nếu chạy hết duration bình thường.
        """
        
        try:
            step_length = traci.simulation.getDeltaT()
        except:
            step_length = 1.0
        
        if step_length <= 0:
            step_length = 1.0
        
        num_steps = max(1, int(duration_sec / step_length))
        get_reward_interval = 5
        step_reward_interval = max(1, int(get_reward_interval / step_length))

        for step_idx in range(num_steps):
            try:
                # 1. Tính reward định kỳ (nếu là baseline test)
                if self.base_line_test and step_idx % step_reward_interval == 0:
                    self._calculate_reward()

                # 2. CHECK: SUMO còn hoạt động không?
                if not traci.isLoaded():
                    print(f"⚠️ SUMO connection lost at step {step_idx}")
                    return True  # Báo dừng ngay

                # 3. CHECK: Còn xe không? (Dùng hàm trực tiếp của TraCI để chính xác)
                # getIDCount: số xe đang chạy trên mạng lưới
                # getMinExpectedNumber: số xe sắp sinh ra
                
                vehs_on_network = traci.vehicle.getIDCount()
                min_expected = traci.simulation.getMinExpectedNumber()

                if vehs_on_network == 0 and min_expected <= 0:
                    # Double check với self.vehicle_detail nếu cần, nhưng ưu tiên traci
                    try:
                        if self.is_evaluate:
                            m = self.traffic_metrics.get_summary()
                            print(f"\n🏁 Episode finished (No vehicles) - Total Reward: {self.total_reward:.2f}")
                            self.traffic_metrics.print_summary(f"RL-{self.algo_name.upper()}", m)
                            self.traffic_metrics.save_data_to_csv(filename=f"results/{self.algo_name}.csv")
                    except:
                        pass
                        
                    print(f"✅ No more vehicles, stopping phase early.")
                    return True  # -> Báo hiệu STOP sớm cho hàm step

                # 4. Chạy 1 bước mô phỏng
                traci.simulation.step()

                # 5. Xử lý xe bị kẹt (Stuck vehicle handling)
                current_time = traci.simulation.getTime()
                if self.stuck_handler.should_check(current_time):
                    stuck_result = self.stuck_handler.handle_all_stuck_vehicles(
                        strategy="remove_only"
                    )
                    if stuck_result['found'] > 0:
                        print(f"  ⚠️ t={current_time:.1f}s: Handled {stuck_result['found']} stuck vehicles")

            except traci.exceptions.FatalTraCIError as e:
                print(f"❌ SUMO disconnected: {e}")
                return True # Báo dừng
                
            except traci.exceptions.TraCIException as e:
                print(f"❌ TraCI error at step {step_idx}: {e}")
                return True # Báo dừng
                
            except Exception as e:
                print(f"❌ Unexpected error at step {step_idx}: {e}")
                import traceback
                traceback.print_exc()
                return True # Báo dừng

        return False # Chạy hết duration mà vẫn còn xe -> False


    def step(self, action):
        """Thực hiện một bước - FIXED VERSION"""
        self.total_step += 1
        
        # --- 1. SWITCH CONNECTION AN TOÀN (QUAN TRỌNG NHẤT) ---
        try:
            if hasattr(self, 'label'):
                traci.switch(self.label)
        except (traci.exceptions.TraCIException, KeyError, Exception) as e:
            print(f"⚠️ Connection lost/closed for {self.label}. Triggering auto-reset.")
            dummy_obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            return dummy_obs, 0.0, True, False, {"error": "connection_lost"}

        # Logic phạt nhẹ nếu đổi pha quá nhanh
        MIN_KEEP_STEPS = 2 
        penalty_invalid = False 

        if self.base_line_test and action is None:
            action = self.current_phase_index

        if self.base_line_test:
            if not hasattr(self, "current_phase"):
                self.current_phase = 0
            else: 
                self.current_phase += 1
                
            action_idx = self.current_phase % len(self.phase_cycle)
            new_phase_index = self.phase_cycle[action_idx]
        else:
            new_phase_index = action

        # Lấy thời gian hiện tại
        try:
            current_time = traci.simulation.getTime()
        except:
            current_time = 0

        time_in_phase = current_time - self.last_phase_change_time
        phase_changed = (new_phase_index != self.current_phase_index)

        # Biến cờ check xem có cần dừng sớm không
        stop_early = False

        # --- THỰC THI ĐỘNG ---
        try:
            if not phase_changed:
                # Giữ pha xanh: chạy simulation và hứng kết quả stop_early
                stop_early = self._run_sim_steps(self.Green_keeping_time)
                
                # ✅ FIX: Nếu stop_early = True, dừng ngay, không chạy tiếp
                if stop_early:
                    print("⚠️ Stop early detected in keep phase")
            else:
                # Đổi pha: Chạy pha vàng trước
                self.apply_phase_last_time[self.current_phase_index] = current_time
                self.phase_change_count += 1
                
                traci.trafficlight.setRedYellowGreenState(
                    self.tls_id, self.yellow_phases[self.current_phase_index])
                
                stop_early = self._run_sim_steps(self.Yellow_phase_duration)
                
                # ✅ FIX: Chỉ chạy tiếp pha xanh mới nếu chưa hết xe trong pha vàng
                if not stop_early:
                    self.current_phase_index = new_phase_index
                    traci.trafficlight.setRedYellowGreenState(
                        self.tls_id, self.green_phases[self.current_phase_index])
                    
                    self.last_phase_change_time = traci.simulation.getTime()
                    
                    # Chạy pha xanh mới
                    phase_duration = self.Green_duration[self.current_phase_index]
                    stop_early = self._run_sim_steps(phase_duration)
                    
                    self.phase_durations[self.current_phase_index] = 0.0
                else:
                    print("⚠️ Stop early detected in yellow phase")
                    
        except Exception as e:
            print(f"❌ Error during simulation steps: {e}")
            import traceback
            traceback.print_exc()
            return (np.zeros(153, dtype=np.float32), -500.0, True, False, 
                {"error": "simulation_failed", "simulation_time": current_time})

        # --- CẬP NHẬT TRẠNG THÁI & DONE ---
        try:
            # Lấy sim_time mới nhất sau khi chạy steps
            if traci.isLoaded():
                sim_time = traci.simulation.getTime()
            else:
                sim_time = current_time

            # ✅ FIX: Logic Done dựa vào tín hiệu stop_early hoặc Timeout
            if stop_early:
                done = True
                print(f"✅ Episode finished (Early Stop - No Vehicles) at t={sim_time:.1f}s")
            elif sim_time > self.Simulation_max_time:
                done = True
                print(f"⏰ Episode done: Timeout at t={sim_time:.1f}s")
            else:
                done = False

            truncated = False

            # Cập nhật các biến đếm bước
            self.phase_step_counts[action] += 1
            if phase_changed:
                self.num_step_last_action = self.steps_since_change
                self.steps_since_change = 0
            else:
                self.steps_since_change += 1 

            # Lấy State và Reward
            self.vehicle_detail = self._get_vehicle_detail()
            observation = self._get_state(phase_changed)
            reward = self._calculate_reward(phase_changed, time_in_phase, done, penalty_invalid)

        except Exception as e:
            print(f"⚠️ Error getting state/reward: {e}")
            observation = np.zeros(153, dtype=np.float32)
            reward = -500.0
            done = True
            truncated = False
            sim_time = 0

        info = {
            "simulation_time": sim_time,
            "phase_changes": self.phase_change_count,
            "time_in_phase": time_in_phase,
            "phase_changed": phase_changed,
        }

        # --- LOGGING VÀ METRICS ---
        if self.is_evaluate:
            self.traffic_metrics.sample_interval = 1
            self.traffic_metrics.update(reward)
            m = self.traffic_metrics.get_summary()
            
            if done: 
                print(f"\n🏁 Episode finished - Total Reward: {reward:.2f}")
                self.traffic_metrics.print_summary(f"RL-{self.algo_name.upper()}", m)
                self.traffic_metrics.save_data_to_csv(filename=f"results/{self.algo_name}.csv")
            else:
                current_phase = self.current_phase_index
                print(f"{self.total_step:<10} | {self.steps_since_change:<12} | {current_phase:<10} | {m['arrived_vehicles']:<12} | "
                f"{m['average_waiting_time']:<10.2f}s | {reward:<10.2f}")
        
        # Cập nhật tracking thời gian phase
        try:
            if traci.isLoaded():
                current_time = traci.simulation.getTime()
                time_in_phase = current_time - self.last_phase_change_time
                self.phase_durations[self.current_phase_index] = time_in_phase
                self.previous_phase = self.current_phase_index
                self.last_action = action
        except:
            pass 

        # --- UPDATE HISTORY TRACKING ---
        try:
            self.phase_history.append(self.current_phase_index)
            self.action_history.append(action)
            
            for phase_idx in range(self.num_phases):
                throughput = self.phase_throughput.get(phase_idx, 0) if hasattr(self, 'phase_throughput') else 0
                waiting = self.phase_vehicle_max_waiting.get(phase_idx, 0.0) if hasattr(self, 'phase_vehicle_max_waiting') else 0.0
                vehicles = self.phase_total_vehicles.get(phase_idx, 0) if hasattr(self, 'phase_total_vehicles') else 0
                
                if phase_idx < len(self.phase_metrics_history):
                    self.phase_metrics_history[phase_idx].append({
                        'throughput': throughput,
                        'waiting': waiting,
                        'vehicles': vehicles
                    })
            
            self.reward_component_history.append({
                'total': reward,
                'throughput': getattr(self, 'reward_throughput_value', 0),
                'waiting': getattr(self, 'reward_waiting_value', 0),
                'stability': getattr(self, 'reward_stability_value', 0)
            })
            
            if self.current_phase_index == action:
                if hasattr(self, 'phase_throughput'):
                    throughput = self.phase_throughput.get(self.current_phase_index, 0)
                    if self.current_phase_index < len(self.phase_effectiveness):
                        self.phase_effectiveness[self.current_phase_index].append(throughput)
                        if len(self.phase_effectiveness[self.current_phase_index]) > 100:
                            self.phase_effectiveness[self.current_phase_index].pop(0)

            self.steps_last_step_phase = self.steps_since_change + 1
        except Exception as e:
            print(f"⚠️ Error updating history: {e}")

        return observation, reward, done, truncated, info


    def _get_vehicle_detail(self):
        # === 1. BRANCH METRICS (30 features) - MAX AGGREGATION ===

        branch_metrics = []
        branch_idx = 0
        branch_index_dict = {}

        phase_idx_convert = {0:2, 1:2, 2:0, 3:0, 4:1, 5:1}
        max_waiting_time = 0 
        current_vehicle_ids = set()
        vehicle_details = {}
        current_branch_vehicle_ids = [set() for _ in range(6)]
        current_phase_vehicle_ids = [set() for _ in range(3)]
        phase_waiting_times = {0: [], 1: [], 2: []}
        total_wait_time = 0.0
        total_lane_length = {}
        # ⭐ THÊM: Dictionary để track halting depth
        branch_halting_depths = {}  # {branch_key: max_halting_distance}
        main_branch_lengths = {}    # {branch_key: lane_length} để dùng cho sub-branch

        for branche in self.branches:
            
            edge_group_string = branche[list(branche.keys())[0]]
            key = list(branche.keys())[0]
            
            # Map branch to phase
            if key.startswith("main_left"):
                branch_index_dict[key] = branch_idx
                phase_idx = phase_idx_convert[branch_idx]

            elif key.startswith("main_straight"):
                branch_index_dict[key] = branch_idx
                phase_idx = phase_idx_convert[branch_idx]

            elif key.startswith("side_branch"):
                branch_index_dict[key] = branch_idx
                phase_idx = phase_idx_convert[branch_idx]

            elif key.startswith("sub"):
                branch_idx = branch_index_dict[key.split("sub_")[-1]] 
                phase_idx = phase_idx_convert[branch_idx]

            # ⭐ Collect metrics PER LANE
            lane_vehicle_counts = []
            lane_halting_counts = []
            lane_speeds = []
            
            total_wait_time_per_branch = []
            total_wait_time_per_lane = 0.0
            total_vehicles = 0
            total_halting = 0
            total_speed = 0.0

            # ⭐ THÊM: Track halting depth cho branch này
            max_halting_distance = 0.0
            lane_length_for_main = 0.0  # Lưu chiều dài để dùng cho sub-branch

            for lane_id in edge_group_string.split():
                try:
                    
                    vehs = traci.lane.getLastStepVehicleNumber(lane_id)
                    halt = traci.lane.getLastStepHaltingNumber(lane_id)
                    speed = traci.lane.getLastStepMeanSpeed(lane_id)
                    lane_length = traci.lane.getLength(lane_id)

                    if not key in total_lane_length:
                        total_lane_length[key] = lane_length

                    #print("total_lane_length: ", total_lane_length)

                    lane_vehicle_counts.append(vehs)
                    lane_halting_counts.append(halt)
                    lane_speeds.append(speed)

                    # Lưu chiều dài lane (dùng cho main branch)
                    if lane_length_for_main == 0.0:
                        lane_length_for_main = lane_length

                    # ✅ CỘNG DỒN METRICS
                    total_vehicles += vehs
                    total_halting += halt
                    if vehs > 0:
                        total_speed += speed * vehs
                    
                    veh_ids = traci.lane.getLastStepVehicleIDs(lane_id)
                    if not key.startswith("sub"):
                        current_vehicle_ids.update(veh_ids)
                        current_branch_vehicle_ids[branch_idx].update(veh_ids)
                        current_phase_vehicle_ids[phase_idx].update(veh_ids)
                    
                    # ⭐ TÍNH HALTING DEPTH
                    for veh_id in veh_ids:
                        try:
                            lane_pos = traci.vehicle.getLanePosition(veh_id)
                            distance_to_junction = lane_length - lane_pos
                            speed_v = traci.vehicle.getSpeed(veh_id)
                            
                            # ⭐ Kiểm tra xe có đang halting không
                            if speed_v < 0.1:  # Xe đang dừng
                                # Nếu là sub-branch, cộng thêm chiều dài main branch
                                if key.startswith("sub"):
                                    main_key = key.replace("sub_", "")
                                    if main_key in main_branch_lengths:
                                        distance_to_junction += main_branch_lengths[main_key]
                                
                                # Cập nhật max halting distance
                                if distance_to_junction > max_halting_distance:
                                    max_halting_distance = distance_to_junction
                            
                            # ⭐ USE ADJUSTED WAITING TIME
                            waiting_time = traci.vehicle.getAccumulatedWaitingTime(veh_id)
                            if max_waiting_time < waiting_time:
                                max_waiting_time = waiting_time
                            total_wait_time_per_lane += waiting_time
                            total_wait_time += (waiting_time/ 30) ** 1.8
                            phase_waiting_times[phase_idx].append(waiting_time)
                            
                            vehicle_details[veh_id] = {
                                'lane': lane_id,
                                'branch_idx': branch_idx,
                                'phase_idx': phase_idx,
                                'distance': distance_to_junction,
                                'speed': speed_v,
                                'waiting_time': waiting_time
                            }
                            
                        except:
                            pass
                    total_wait_time_per_branch.append(total_wait_time_per_lane)
                    total_wait_time_per_lane = 0.0
                except:
                    continue
            
            # ⭐ Lưu chiều dài main branch (để sub-branch dùng)
            if not key.startswith("sub") and lane_length_for_main > 0:
                main_branch_lengths[key] = lane_length_for_main
            
            # ⭐ Lưu halting depth
            # Nếu là sub-branch, merge vào main branch
            if key.startswith("sub"):
                main_key = key.replace("sub_", "")
                if main_key in branch_halting_depths:
                    # Lấy max giữa main và sub
                    branch_halting_depths[main_key] = max(
                        branch_halting_depths[main_key], 
                        max_halting_distance
                    )
                else:
                    branch_halting_depths[main_key] = max_halting_distance
            else:
                # Main branch: khởi tạo hoặc update
                if key not in branch_halting_depths:
                    branch_halting_depths[key] = max_halting_distance
                else:
                    branch_halting_depths[key] = max(
                        branch_halting_depths[key],
                        max_halting_distance
                    )
            
            # ⭐ LẤY MAX thay vì AVERAGE
            max_vehicles = max(lane_vehicle_counts) if lane_vehicle_counts else 0
            max_halting = max(lane_halting_counts) if lane_halting_counts else 0
            avg_speed = total_speed / total_vehicles if total_vehicles > 0 else 0.0
            max_lane_wait_time = max(total_wait_time_per_branch) if total_vehicles > 0 else 0.0

            speed_factor = 1.0 - (avg_speed / 15.0) if avg_speed < 15.0 else 0.0
            load_factor = (max_vehicles * 0.4 + 
                        max_halting * 0.4 + 
                        speed_factor * 0.2)
            
            # ⭐ Chỉ append branch_metrics cho main branch (bỏ qua sub)

            branch_metrics.append({
                'branch_idx': key,
                'vehicles': max_vehicles,
                'halting': max_halting,
                'phase_idx': phase_idx,
                'waiting_time': sum(total_wait_time_per_branch),
                'speed': avg_speed,
                'load': min(load_factor, 2.0),
                "max_waiting_time": max_waiting_time
            })
            
            branch_idx += 1


        # ⭐ Tính tổng halting depth
        total_halting_depth = sum(branch_halting_depths.values())

        # ⭐ RETURN thêm 2 giá trị mới
        return [
            branch_metrics, 
            current_branch_vehicle_ids, 
            current_vehicle_ids, 
            vehicle_details, 
            phase_waiting_times, 
            current_phase_vehicle_ids, 
            total_wait_time,
            branch_halting_depths,  # ← MỚI: Dict {branch_key: max_distance}
            total_halting_depth,     # ← MỚI: Tổng chiều dài kẹt
            total_lane_length
        ]

    def _get_state(self, phase_changed = True):
        branch_metrics, current_branch_vehicle_ids, current_vehicle_ids, vehicle_details, phase_waiting_times, _, _, _, _, _ = self.vehicle_detail
        state_features = []


        # 2 giá trị từ flow metrics 
        phase_one_hot = [0] * self.num_phases # One-hot encoding pha hiện tại
        current_phase_one_hot = phase_one_hot.copy()
        current_phase_one_hot[self.current_phase_index] = 1


        state_features.extend(current_phase_one_hot) # 3 giá trị
        state_features.append(int(phase_changed))
        state_features.append(self.steps_since_change)


        # 48 giá trị từ branch metrics
        for branch_metric in branch_metrics:
            state_features.extend([
                branch_metric['vehicles'], # tổng branch số xe: 6 branch
                branch_metric['halting'], # tổng xe chờ < 0,1m/s
                branch_metric['waiting_time'], # thời gian đợi,tổng thời gian đợi branch
                branch_metric['speed'],
            ])
        

        self.curren_state_features = state_features.copy()


        last_step = (len(state_features) - 3) * [0.0]
        if hasattr(self, 'last_step_state_features'):
            last_step = self.last_step_state_features.copy()


        last_last_step = (len(state_features) - 3) * [0.0]
        if hasattr(self, 'last_last_step_state_features'):
            last_last_step = self.last_last_step_state_features.copy()


        if hasattr(self, 'last_step_state_features'):
            self.last_last_step_state_features = self.last_step_state_features.copy()

        self.last_step_state_features = state_features[3:].copy()

        #print(len(state_features), len(last_step), len(last_last_step))
        state_features.extend(last_step)
        state_features.extend(last_last_step)

        observation = np.array(state_features, dtype=np.float32)
        
        #print(f"🔍 Observation features (len={len(observation)})")

        return observation 


    def _calculate_reward(self, phase_changed = None, time_in_phase = None, done = False, penalty_invalid = False):
        # === Reward components ===
        
        THROUGHPUT_REWARD = 0.2
        FREE_SPACE_BONUS = 0.001
        #WAIT_REDUCE_BONUS = 0.005



        # === Penalty components ===
        WAITING_TIME_PENALTY = -0.05 #
        MAX_WAITING_TIME_PENALTY = -1
        #EMPTY_TIME_PENALTY = -0.3
        HALTING_PENALTY = -0.05 
        INVALID_CHANGE_PENALTY = -2.0
        PHASE_CHANGED_PENALTY = -5.0 

        penalty_waiting_time = 0.0
        max_waiting_calc = 0.0
        empty_penalty = 0.0
        halting_penalty = 0.0
        total_reward = 0.0
        phase_changed_penalty = 0.0
        #wait_reduce_bonus = 0.0
        invalid_phase_change_penalty = 0.0
        max_waiting = 0.0
        total_halting = 0
        num_throughput_vehicle = 0

        reward_throughput = 0.0

        try:
            if not hasattr(self, "empty_time"):
                self.empty_time = 0.0


            
            # Lấy thông tin xe
            branch_metrics, _, current_vehicle_ids, vehicle_details, phase_waiting_times, current_phase_vehicle_ids, total_wait_time, branch_halting_depths, total_halting_depth, total_lane_length = self.vehicle_detail

            if phase_changed:
                if self.steps_last_step_phase < 5:
                    # Phạt lũy tiến: Càng đổi sớm càng phạt nặng
                    # Ví dụ: Mới chạy 1 step đã đổi -> Phạt gấp 3
                    # Chạy 3 step mới đổi -> Phạt gấp 1
                    severity = (5 - self.steps_last_step_phase) 
                    phase_changed_penalty = PHASE_CHANGED_PENALTY * severity # -5.0 * 3 = -15.0
                else:
                    # Vẫn phạt nhẹ việc đổi pha để khuyến khích sự ổn định (Option)
                    phase_changed_penalty = -2.0

            # accumulate waiting time , obs : 

            # 5, 0, 5
            # 10, 0 , 10
            # 0 , 15, 15 => là xã của đường phụ chả đường chỉnh 
            # mỗi xe, mỗi phase -> 2 + 2 + 2 = 8^2 = 64, 2 + 2 = 4^2 = 16
            # mỗi xe: 2^2 + 2^2 + 2^2 = 12 => 8 
            # cái đường chính, mỗi lần tăng ít, nhựng lớn => mũ bả đường phụ 2^3 = 8 => tăng nhanh ? thúc mô hình đổi nhanh ? ^3 ? waiting > phase_change 
            # 1 phase 

            weak_bonus = 1.0
            if self.current_phase_index != 0:
                weak_bonus = 3.0

            # === TÍNH THROUGHPUT ===
            if hasattr(self, 'last_vehicle_ids'):
                vehicles_passed_set = self.last_vehicle_ids[self.current_phase_index] - current_phase_vehicle_ids[self.current_phase_index]
                num_throughput_vehicle = len(vehicles_passed_set)
                
                reward_throughput = num_throughput_vehicle * THROUGHPUT_REWARD * weak_bonus
            # Tính free space in traffic
            

            # TÍNH TOÁN MAX WAITING TIME PENALTY
            for phase_idx in range(3):
                
                if len(phase_waiting_times[phase_idx]) > 0 and max_waiting < max(phase_waiting_times[phase_idx]):
                    max_waiting = max(phase_waiting_times[phase_idx])

            if max_waiting < 90.0:
                max_waiting_calc = 0.0
            else:
                excess = max_waiting - 90.0
                # Giới hạn số mũ tối đa là 1.5 hoặc 2.0 thôi để tránh bùng nổ
                exponent = 1 + (excess // 20) * 0.1
                exponent = min(exponent, 1.5) # <--- QUAN TRỌNG: Kẹp trần số mũ
                
                # Tính toán lại max_waiting đã penalty
                max_waiting_calc = excess ** exponent

            # phase_waiting_time = {0 : 0, 1 : 0, 2 : 0}
            # phase_halting = {0 : 0, 1 : 0, 2 : 0}
            # for branch in branch_metrics:
            #     phase_waiting_time[branch["phase_idx"]] += branch['waiting_time']
            #     phase_halting[branch["phase_idx"]] += branch['halting']

            # total_waiting_time = 0.0
            # for phase_idx in range(3):
            #     print(phase_waiting_time[phase_idx])
            #     total_waiting_time += (phase_waiting_time[phase_idx] / 75)**2


            penalty_waiting_time =  total_wait_time * WAITING_TIME_PENALTY  + max_waiting_calc * MAX_WAITING_TIME_PENALTY
            #multi_waiting_time = -1 * (abs(penalty_waiting_time) ** 1.1)

            total_halting = sum([b['halting'] for b in branch_metrics])

            halting_penalty = total_halting * HALTING_PENALTY



            # Calculate penalty for empty phase when others have vehicles
            vehicles_in_green_phase = 0    # Xe ở hướng đang xanh
            vehicles_in_red_phases = 0     # Xe ở các hướng đang đỏ (đang chờ)
            
            for branch in branch_metrics:
                # Bỏ qua các làn phụ
                if not branch["branch_idx"].startswith("sub"):
                    
                    if branch["phase_idx"] == self.current_phase_index:
                        # Cộng vào nhóm đang được đi (Đèn xanh)
                        vehicles_in_green_phase += branch["vehicles"]
                    else:
                        # Cộng vào nhóm đang phải chờ (Đèn đỏ)
                        vehicles_in_red_phases += branch["vehicles"]

            # ĐIỀU KIỆN PHẠT: 
            # 1. Hướng đang xanh không có xe (vehicles_in_green_phase < 1)
            # 2. VÀ Hướng khác đang có xe chờ (vehicles_in_red_phases > 0)
            if vehicles_in_green_phase < 1 and vehicles_in_red_phases > 0:
                # Phạt càng nặng nếu để tình trạng này kéo dài
                self.empty_time += 1
            else:
                self.empty_time = 0.0

            # = min(self.empty_time, 30) * EMPTY_TIME_PENALTY

            if penalty_invalid:
                invalid_phase_change_penalty = INVALID_CHANGE_PENALTY
            # Total bonus
            total_bonus = (reward_throughput)

            # Total penalty
            total_penalty = (penalty_waiting_time + 
                             #invalid_phase_change_penalty +
                             phase_changed_penalty)
                            
            #Final reward
            total_reward = total_penalty + total_bonus 
            current_time = traci.simulation.getTime()
            # === CẬP NHẬT LOGGING MỚI ===
            if self.log_each_step or done:
                # Logic chọn màu cho Total Reward
                total_color = Col.GREEN if total_reward >= 0 else Col.RED
                
                # Format dòng kẻ ngang
                print(f"{Col.CYAN}{'-'*65}{Col.RESET}")
                print(f" 📊 {Col.BOLD}Step Analysis [time: {Col.YELLOW}{current_time}{Col.RESET}] )")
                print(f" 📊 {Col.BOLD}Step Analysis [Phase: {Col.YELLOW}{self.current_phase_index}{Col.RESET}] | Steps since change: {self.steps_since_change}")
                
                # 1. Phần thống kê trạng thái thực tế (Context)
                print(f"    {Col.BOLD}• Traffic State:{Col.RESET}")
                print(f"      - Halted Vehicles: {Col.YELLOW}{int(total_halting):>4}{Col.RESET} vehs    (Penalty Coeff: {HALTING_PENALTY})")
                print(f"      - Max Waiting:     {Col.YELLOW}{max_waiting:>6.1f}{Col.RESET} s     (Threshold: 90.0s)")
                print(f"      - Empty Counter:   {Col.YELLOW}{int(self.empty_time):>4}{Col.RESET} steps")
                print(f"      - Throughput Vehicles:   {Col.YELLOW}{int(num_throughput_vehicle):>4}{Col.RESET} vehs")
                print(f"      - Total Halting depht:   {Col.YELLOW}{int(total_halting_depth):>4}{Col.RESET} metres / {sum(total_lane_length.values())} metres")

                # 2. Phần chi tiết điểm thưởng/phạt (Score Breakdown)
                print(f"    {Col.BOLD}• Reward Breakdown:{Col.RESET}")
                
                # Bonus
                
                print(f"      {Col.GREEN}[+]{Col.RESET} throughput Bonus:             {Col.GREEN}+{reward_throughput:>7.4f}{Col.RESET}")
                # Penalties (In màu đỏ để dễ thấy điểm bị trừ)
                # Lưu ý: In giá trị thực tế của penalty để biết cái nào đang kéo điểm xuống nhiều nhất
                print(f"      {Col.RED}[-]{Col.RESET} phase changed penalty:        {Col.RED}{phase_changed_penalty:>8.4f}{Col.RESET}")
                #print(f"      {Col.RED}[-]{Col.RESET} Halting Pen:                  {Col.RED}{halting_penalty:>8.4f}{Col.RESET}") 
                print(f"      {Col.RED}[-]{Col.RESET} Waiting Pen:                  {Col.RED}{penalty_waiting_time:>8.4f}{Col.RESET}")
                print(f"      {Col.RED}[-]{Col.RESET} Empty Pen:                    {Col.RED}{empty_penalty:>8.4f}{Col.RESET}")
                print(f"      {Col.RED}[-]{Col.RESET} invalid change Pen:           {Col.RED}{invalid_phase_change_penalty:>8.4f}{Col.RESET}")

                # 3. Tổng kết
                print(f"    {Col.CYAN}{'-'*30}{Col.RESET}")
                print(f"    🏆 {Col.BOLD}TOTAL REWARD:{Col.RESET}           {total_color}{total_reward:>8.4f}{Col.RESET}")
                print(f"{Col.CYAN}{'-'*65}{Col.RESET}")


            # === CẬP NHẬT TRACKING ===
            self.last_vehicle_ids = current_phase_vehicle_ids.copy()
            self.last_vehicle_details = vehicle_details.copy()
            self.old_total_wait_time = total_wait_time
            self.last_reward_throughput = reward_throughput
            return float(total_reward)
        
        except Exception as e:
            print(f"❌ Lỗi _calculate_reward: {e}")
            import traceback
            traceback.print_exc()
            return 0.0


    # def calculate_halting_depth(self):
    #     """
    #     Tính chiều dài đoạn đường bị kẹt xe (bao gồm cả sub-branches)
        
    #     Logic:
    #     - Mỗi branch chính có thể có sub-branch (phần kéo dài)
    #     - Cần tính TỔNG chiều dài từ junction đến xe halting xa nhất
    #     """
    #     branch_halting_lengths = {}
    #     total_halting_length = 0.0
    #     total_lengh_lane = 0.0
    #     # Nhóm branch chính với sub-branch của nó
    #     branch_groups = self._group_branches_with_subs()
        
    #     for main_branch_key, lane_groups in branch_groups.items():
    #         # Tìm xe halting xa junction nhất trong TOÀN BỘ nhóm (main + sub)
    #         max_halting_distance = 0.0
            
    #         for lane_group in lane_groups:
    #             edge_group_string = lane_group['lanes']
    #             is_sub = lane_group['is_sub']
                
    #             for lane_id in edge_group_string.split():
    #                 try:
    #                     lane_length = traci.lane.getLength(lane_id)
    #                     veh_ids = traci.lane.getLastStepVehicleIDs(lane_id)
                        
    #                     for veh_id in veh_ids:
    #                         try:
    #                             speed = traci.vehicle.getSpeed(veh_id)
                                
    #                             if speed < 0.1:  # Xe đang halting
    #                                 lane_pos = traci.vehicle.getLanePosition(veh_id)
    #                                 distance_to_junction = lane_length - lane_pos
    #                                 total_lengh_lane += lane_length
    #                                 # ⭐ NẾU LÀ SUB-BRANCH: Cộng thêm chiều dài branch chính
    #                                 if is_sub:
    #                                     main_lane_length = self._get_main_branch_length(main_branch_key)
    #                                     distance_to_junction += main_lane_length
                                    
    #                                 # Cập nhật max distance
    #                                 if distance_to_junction > max_halting_distance:
    #                                     max_halting_distance = distance_to_junction
                                        
    #                         except:
    #                             continue
                                
    #                 except:
    #                     continue
            
    #         # Lưu kết quả
    #         branch_halting_lengths[main_branch_key] = max_halting_distance
    #         total_halting_length += max_halting_distance
        
    #     return {
    #         'total_halting_length': total_halting_length,
    #         'branch_details': branch_halting_lengths,
    #         "total_lengh_lane": total_lengh_lane,
    #     }


    # def _group_branches_with_subs(self):
    #     """
    #     Nhóm các branch chính với sub-branch của chúng
        
    #     Returns:
    #         dict: {
    #             'main_left_0': [
    #                 {'lanes': 'lane1 lane2', 'is_sub': False},
    #                 {'lanes': 'lane3 lane4', 'is_sub': True}
    #             ],
    #             ...
    #         }
    #     """
    #     branch_groups = {}
        
    #     for branch in self.branches:
    #         branch_key = list(branch.keys())[0]
    #         lanes = branch[branch_key]
            
    #         if branch_key.startswith("sub_"):
    #             # Sub-branch: tìm branch chính của nó
    #             main_branch_key = branch_key.replace("sub_", "")
                
    #             if main_branch_key not in branch_groups:
    #                 branch_groups[main_branch_key] = []
                
    #             branch_groups[main_branch_key].append({
    #                 'lanes': lanes,
    #                 'is_sub': True
    #             })
                
    #         else:
    #             # Branch chính
    #             if branch_key not in branch_groups:
    #                 branch_groups[branch_key] = []
                
    #             # Insert ở đầu (main branch đi trước sub)
    #             branch_groups[branch_key].insert(0, {
    #                 'lanes': lanes,
    #                 'is_sub': False
    #             })
        
    #     return branch_groups


    # def _get_main_branch_length(self, main_branch_key):
    #     """
    #     Lấy chiều dài trung bình của branch chính
    #     (dùng để cộng vào khoảng cách của sub-branch)
    #     """
    #     for branch in self.branches:
    #         branch_key = list(branch.keys())[0]
            
    #         if branch_key == main_branch_key:
    #             lanes = branch[branch_key]
                
    #             # Lấy chiều dài lane đầu tiên (giả sử các lane cùng độ dài)
    #             first_lane = lanes.split()[0]
    #             try:
    #                 return traci.lane.getLength(first_lane)
    #             except:
    #                 return 0.0
        
    #     return 0.0


    def close(self):
        """
        Đóng môi trường - FIXED for Dual Environment
        Chỉ đóng connection của chính nó, KHÔNG ảnh hưởng connection khác
        """
        print(f"\n🔄 Closing environment...")
        
        # 1. Đóng connection TraCI của chính env này (theo label)
        try:
            if hasattr(self, 'label'):
                print(f"   Closing TraCI connection: {self.label}")
                conn = traci.getConnection(self.label)
                if conn:
                    conn.close()
                    print(f"   ✅ Closed connection: {self.label}")
        except Exception as e:
            print(f"   ⚠️ Error closing connection: {e}")
        
        # 2. Kill SUMO process
        try:
            if hasattr(self, "sumo_process") and self.sumo_process:
                print(f"   Killing SUMO process (PID: {self.sumo_process.pid})...")
                self.sumo_process.kill()
                self.sumo_process.wait(timeout=5)
                self.sumo_process = None
                print(f"   ✅ Process killed")
        except Exception as e:
            print(f"   ⚠️ Error killing process: {e}")
        
        print(f"✅ Environment closed\n")


    def _create_yellow_phase(self, green_phase_state):
        """Tạo pha vàng từ pha xanh"""
        return "".join(['y' if c.lower() == 'g' else c for c in green_phase_state])
        

def find_free_port(port_seed=None):
    """
    Hàm tìm port rảnh tự động nhờ OS.
    Tham số port_seed bị bỏ qua vì không cần thiết nữa (để tương thích ngược).
    """
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        # Bind vào port 0: Windows sẽ tự động chọn một port rảnh bất kỳ
        s.bind(('', 0))
        # Lấy số port mà Windows vừa cấp
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port = s.getsockname()[1]
        return port

class Col:
    CYAN = '\033[32m'
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BOLD = '\033[1m'
    RESET = '\033[0m'