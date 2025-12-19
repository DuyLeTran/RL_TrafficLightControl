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
from .scene_generator import _generate_random_scenarios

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
    1.Reward function đơn giản, không mâu thuẫn
    2.Penalty rõ ràng cho việc đổi đèn liên tục
    3.Observation chuẩn hóa động (không clip)
    4.Sử dụng delta metrics để đánh giá improvement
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

        self.phase_duration_history = {
            0: [],  # Pha chính
            1: [],  # Pha phụ
            2: []   # Pha rẽ trái
        }
        self.phase_names = {
            0: "Pha Chính",
            1: "Pha Phụ", 
            2: "Pha Rẽ Trái"
        }
        self.phase_start_time = 0.0  # Thời điểm phase hiện tại bắt đầu
        self.initialize_reset = False

        self.algo_name = algo_name
        if base_line_test:
            self.algo_name = f"baseline_{algo_name}"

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
        import shutil

        # ...trong hàm __init__ ...
        if gui:
            self.sumo_binary = shutil.which("sumo-gui") or os.path.join(os.environ['SUMO_HOME'], 'bin', 'sumo-gui')
        else:
            self.sumo_binary = shutil.which("sumo") or os.path.join(os.environ['SUMO_HOME'], 'bin', 'sumo')

        if not os.path.exists(self.sumo_binary) and not shutil.which("sumo"):
            raise FileNotFoundError("Không tìm thấy SUMO binary.Hãy kiểm tra biến môi trường PATH hoặc SUMO_HOME.")
            
        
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
            shape=(65,),  # 71 + 40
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




        print("✅ SumoEnv khởi tạo với observation space: 65 features (có flow metrics)")
        

    def get_phase_statistics(self):
        """Lấy thống kê phase durations để gửi cho dashboard"""
        stats = {}
        
        for phase_idx in range(self.num_phases):
            history = self.phase_duration_history[phase_idx]
            
            if len(history) > 0:
                stats[phase_idx] = {
                    'name': self.phase_names.get(phase_idx, f"Phase {phase_idx}"),
                    'count': len(history),
                    'last': history[-1],
                    'avg': float(np.mean(history)),
                    'min': float(np.min(history)),
                    'max': float(np.max(history)),
                    'std': float(np.std(history)) if len(history) > 1 else 0.0,
                    'history': history[-20:]  # Lấy 20 lần gần nhất
                }
            else:
                stats[phase_idx] = {
                    'name': self.phase_names.get(phase_idx, f"Phase {phase_idx}"),
                    'count': 0,
                    'last': 0.0,
                    'avg': 0.0,
                    'min': 0.0,
                    'max': 0.0,
                    'std': 0.0,
                    'history': []
                }
        
        return stats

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
        """
        Chọn scenario theo curriculum learning với khả năng tự tạo scenarios mới
        """
        # ========== 1.XỬ LÝ TEST MODE ==========
        if self.is_test:
            group_keys = list(self.scenarios.keys())
            last_group = self.scenarios[group_keys[-1]]
            return [last_group[-1]], 0

        # ========== 2.XÁC ĐỊNH CÁC NHÓM ĐƯỢC PHÉP DÙNG ==========
        available_groups = []
        group_weights = []

        if self.clustering:
            # --- LOGIC CHUYỂN TẬP (CURRICULUM) ---
            current_group_data = self.scenarios[str(self.scenario_index)]
            
            if self.random:
                # Mode random: Chuyển tập khi đã chạy đủ số lần lặp
                if self.scenario_repeat_record >= self.scenario_repeat:
                    self.scenario_index += 1
                    self.scenario_repeat = self.default_scenario_repeat + self.scenario_index
                    self.scenario_repeat_record = 0
                    print(f"\n🎯 [CURRICULUM] Unlocked Group {self.scenario_index}! Total groups: {self.scenario_index + 1}")
            else:
                # Mode sequential: Chuyển tập khi đã chạy hết các scenario trong group
                if self.scene_index >= len(current_group_data):
                    self.scene_index = 0
                    self.scenario_index += 1
                    print(f"\n🎯 [CURRICULUM] Unlocked Group {self.scenario_index}! Total groups: {self.scenario_index + 1}")
            
            # Kiểm tra nếu đã học hết tất cả các tập
            if self.scenario_index >= len(self.scenarios):
                print(f"\n🎓 [CURRICULUM COMPLETE] All {len(self.scenarios)} groups unlocked!")
                print(f"🎲 [AUTO-GENERATION] Switching to auto-generated random scenarios mode.")
                self.random = True
                self.clustering = False
                self.scenario_index = len(self.scenarios) - 1
                
                # BẬT CHẾ ĐỘ TỰ ĐỘNG TẠO SCENARIOS
                if not hasattr(self, 'auto_generation_mode'):
                    self.auto_generation_mode = True
                    self.generated_scenarios = []
                    print("✨ [AUTO-GEN] Initialized auto-generation mode")
            
            # --- CỘNG DỒN TẬP (ACCUMULATE) ---
            if not getattr(self, 'auto_generation_mode', False):
                all_keys = sorted(list(self.scenarios.keys()), key=lambda x: int(x))
                max_index = min(self.scenario_index + 1, len(all_keys))
                
                for i in range(max_index):
                    available_groups.append(self.scenarios[all_keys[i]])
                
                print(f"  📚 [CURRICULUM] Using groups 0-{max_index-1} (Total: {len(available_groups)} groups)")
            else:
                # MODE TỰ ĐỘNG TẠO: Dùng cả scenarios cũ + scenarios mới
                for key in sorted(self.scenarios.keys(), key=lambda x: int(x)):
                    available_groups.append(self.scenarios[key])
                
                # Thêm nhóm scenarios tự động tạo
                if len(self.generated_scenarios) > 0:
                    available_groups.append(self.generated_scenarios)
                
                print(f"  🎲 [AUTO-GEN MODE] Using {len(available_groups)-1} original groups + 1 generated group")

        else:
            # Không clustering: Lấy TẤT CẢ các nhóm
            for key in sorted(self.scenarios.keys(), key=lambda x: int(x)):
                available_groups.append(self.scenarios[key])
            print(f"  📚 [FULL MODE] Using all {len(available_groups)} groups")

        # ========== 3.TÍNH TRỌNG SỐ CHO CÁC NHÓM ==========
        num_groups = len(available_groups)

        if num_groups == 0:
            # Fallback
            available_groups = [value for value in self.scenarios.values()]
            group_weights = [1.0 / len(available_groups)] * len(available_groups)
        elif self.weight_for_scenes:
            # Dùng trọng số có sẵn
            group_weights = self.weight_for_scenes[:num_groups]
        else:
            # Tính trọng số geometric
            if getattr(self, 'auto_generation_mode', False) and len(self.generated_scenarios) > 0:
                # Khi ở chế độ auto-gen: Ưu tiên scenarios mới (70%)
                base_weight = 0.3 / (num_groups - 1) if num_groups > 1 else 0.3
                group_weights = [base_weight] * (num_groups - 1) + [0.7]
            else:
                # Logic geometric bình thường
                weight_for_cluster = 0.5
                weight_need_divide = 1.0
                group_weights = []
                
                for i in range(num_groups):
                    if i == num_groups - 1:
                        current_weight = weight_need_divide
                    else:
                        current_weight = weight_need_divide * weight_for_cluster
                        weight_need_divide -= current_weight
                    group_weights.append(current_weight)
                
                group_weights.reverse()

        # Normalize weights
        total_weight = sum(group_weights)
        if total_weight > 0:
            group_weights = [w / total_weight for w in group_weights]

        print(f"  ⚖️  Group weights: {[f'{w:.3f}' for w in group_weights]}")

        # ========== 4.CHỌN NHÓM & KỊCH BẢN ==========
        chosen_scenario_index = 0
        current_scenario_list = []

        if self.random:
            # --- MODE RANDOM ---
            # A.Chọn NHÓM dựa trên trọng số
            selected_group_idx = random.choices(
                list(range(len(available_groups))),
                weights=group_weights,
                k=1
            )[0]
            current_scenario_list = available_groups[selected_group_idx]
            
            # B.Nếu là nhóm auto-generated và đang rỗng, tạo scenarios mới
            if (getattr(self, 'auto_generation_mode', False) and 
                selected_group_idx == len(available_groups) - 1 and 
                len(current_scenario_list) == 0):
                
                print("  🔄 [AUTO-GEN] Generating new random scenarios...")
                current_scenario_list = _generate_random_scenarios()
                self.generated_scenarios = current_scenario_list
            
            # C.Chọn SCENARIO trong nhóm dựa trên flow_multiplier
            if len(current_scenario_list) > 0:
                if self.last_scenarios_use is None or self.last_scenarios_use != current_scenario_list:
                    # Tính lại trọng số cho nhóm mới
                    total_rate = sum(s["flow_multiplier"] for s in current_scenario_list)
                    self.scenarios_spawn_rate = [s["flow_multiplier"] / total_rate for s in current_scenario_list]
                    self.current_scenarios_spawn_rate = self.scenarios_spawn_rate.copy()
                
                chosen_scenario_index = random.choices(
                    list(range(len(current_scenario_list))),
                    weights=self.current_scenarios_spawn_rate,
                    k=1
                )[0]
                
                # Reset trọng số của scenario đã chọn
                self.current_scenarios_spawn_rate[chosen_scenario_index] = 0
                if sum(self.current_scenarios_spawn_rate) == 0:
                    self.current_scenarios_spawn_rate = self.scenarios_spawn_rate.copy()
                    
                    # Nếu đã chọn hết scenarios trong nhóm auto-gen, tạo batch mới
                    if (getattr(self, 'auto_generation_mode', False) and 
                        selected_group_idx == len(available_groups) - 1):
                        print("  🔄 [AUTO-GEN] Refreshing scenario pool...")
                        self.generated_scenarios = _generate_random_scenarios()
            else:
                # Fallback nếu không có scenario nào
                chosen_scenario_index = 0
            
            self.scenario_repeat_record += 1
            
            is_generated = (getattr(self, 'auto_generation_mode', False) and 
                        selected_group_idx == len(available_groups) - 1)
            group_label = "🎲GENERATED" if is_generated else f"Group {selected_group_idx}"
            print(f"  ✅ Chosen: {group_label} | Scenario {chosen_scenario_index}/{len(current_scenario_list)-1}")

        else:
            # --- MODE SEQUENTIAL ---
            current_scenario_list = available_groups[-1]
            chosen_scenario_index = self.scene_index % len(current_scenario_list)
            
            self.scenario_repeat_record += 1
            if self.scenario_repeat_record >= self.scenario_repeat:
                self.scene_index += 1
                self.scenario_repeat_record = 0
            
            print(f"  ✅ Sequential: Group {len(available_groups)-1} | Scenario {chosen_scenario_index}/{len(current_scenario_list)-1} | Repeat {self.scenario_repeat_record}/{self.scenario_repeat}")

        # Lưu trạng thái
        self.last_scenarios_use = current_scenario_list

        return current_scenario_list, chosen_scenario_index


    def _start_sumo(self):
        """Khởi động SUMO với port tự động và Label riêng biệt"""
        self.port = find_free_port(self.port_seed)
        
        # 1.Đặt tên Label duy nhất (Ví dụ: sumo_65840)
        self.label = f"sumo_{self.port}"

        # Kiểm tra file cấu hình
        if not os.path.exists(self.sumocfg_path):
            raise FileNotFoundError(f"❌ File SUMO config không tồn tại: {self.sumocfg_path}")

        step_length = "0.1"
        if not self.is_test:
            step_length = "1"

        print("step length: ", step_length)
        # Cấu hình lệnh chạy
        sumo_cmd = [
            self.sumo_binary,
            "-c", self.sumocfg_path,
            "--remote-port", str(self.port),
            "--no-warnings", "true",
            "--no-step-log", "true",
            "--time-to-teleport", "-1",
            "--collision.action", "warn",
            "--start", "true",
            "--step-length", "1",
            "--waiting-time-memory", "10000",
            "--quit-on-end", "true", # Quan trọng: Không để SUMO tự tắt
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
            
        if os.path.exists(route_file):
            print("route_file: ", route_file)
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
            
                

    # Tìm và SỬA method reset() trong class SumoEnv

    def reset(self, seed=None, options=None):
        """Reset môi trường - FIXED VERSION"""
        super().reset(seed=seed)
        
        # Đóng kết nối cũ
        try:
            if hasattr(self, 'label'):
                conn = traci.getConnection(self.label)
                if conn:
                    conn.close()
        except:
            pass

        try:
            if hasattr(self, "sumo_process") and self.sumo_process:
                self.sumo_process.kill()
                self.sumo_process.wait(timeout=5)
                self.sumo_process = None
        except:
            pass

        # XÓA ĐOẠN NÀY - Đây là nguyên nhân gây lỗi! 
        # if self.is_test and self.initialize_reset:
        #     return np.zeros(self.observation_space.shape), {}

        time.sleep(1.0)
        self.num_episode += 1
        self._start_sumo()
        if hasattr(self, 'label'):
            traci.switch(self.label)
        time.sleep(1.0)
        
        # Đặt pha ban đầu
        try:
            traci.trafficlight.setRedYellowGreenState(self.tls_id, self.green_phases[0])
            self.current_phase_index = 0
            self.last_phase_change_time = traci.simulation.getTime()
            self.phase_change_count = 0
        except traci.exceptions.FatalTraCIError as e:
            raise RuntimeError(f"TraCI không sẵn sàng: {e}")
        
        self.vehicle_detail = self.traffic_metrics._get_vehicle_detail(self.branches)
        self._run_sim_steps(self.Green_start_time)


        try:
            traci.trafficlight.setRedYellowGreenState(self.tls_id, self.green_phases[0])
            self.current_phase_index = 0
            self.last_phase_change_time = traci.simulation.getTime()
            self.phase_change_count = 0
            
            # ✅ INIT phase_start_time
            self.phase_start_time = self.last_phase_change_time  # THÊM dòng này
            
        except traci.exceptions.FatalTraCIError as e:
            raise RuntimeError(f"TraCI không sẵn sàng: {e}")

        # Reset metrics
        self.last_metrics = {
            'total_waiting_time': 0.0,
            'total_vehicles': 0,
            'main_halting':  0,
            'side_halting': 0,
            'side_wait_time': 0.0,
        }

        # Reset flow tracking
        self.last_branch_vehicle_counts = [0] * 6
        self.last_measurement_time = traci.simulation.getTime()
        print("🔄 Flow metrics tracking reset")

        self.last_action = 0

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
        self.steps_last_step_phase = 1
        self.metrics_history.clear()
        self.last_step_metrics = {
            'waiting_time': 0.0,
            'vehicles': 0,
            'halting':  0,
        }
        self.waiting_manager.reset()
        self.scenario_name = None
        self.vehicle_detail = self.traffic_metrics._get_vehicle_detail(self.branches)
        
        # QUAN TRỌNG: Trả về observation với đúng shape (65,)
        # VecFrameStack sẽ tự động stack thành (195,)
        obs = self._get_state()
        
        # Đảm bảo obs có đúng dtype và shape
        obs = np.asarray(obs, dtype=np.float32).flatten()
        
        # Verify shape
        expected_shape = self.observation_space.shape[0]  # 65
        if obs.shape[0] != expected_shape: 
            print(f"⚠️ Warning: obs shape {obs.shape} != expected {expected_shape}, padding/truncating")
            if obs.shape[0] < expected_shape:
                obs = np.pad(obs, (0, expected_shape - obs.shape[0]), mode='constant')
            else:
                obs = obs[: expected_shape]
        
        self.initialize_reset = True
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
                # 1.Tính reward định kỳ (nếu là baseline test)
                # if self.base_line_test and step_idx % step_reward_interval == 0:
                #     self._calculate_reward()

                # 2.CHECK: SUMO còn hoạt động không?
                if not traci.isLoaded():
                    print(f"⚠️ SUMO connection lost at step {step_idx}")
                    return True  # Báo dừng ngay

                # 3.CHECK: Còn xe không? (Dùng hàm trực tiếp của TraCI để chính xác)
                # getIDCount: số xe đang chạy trên mạng lưới
                # getMinExpectedNumber: số xe sắp sinh ra
                
                vehs_on_network = traci.vehicle.getIDCount()
                min_expected = traci.simulation.getMinExpectedNumber()

                if vehs_on_network == 0 and min_expected <= 1:
                    # Double check với self.vehicle_detail nếu cần, nhưng ưu tiên traci
                    try:
                        if self.is_evaluate:
                            m = self.traffic_metrics.get_summary()
                            print(f"\n🏁 Episode finished (No vehicles) - Total Reward: {self.total_reward:.2f}")
                            self.traffic_metrics.print_summary(f"RL-{self.algo_name.upper()}", m)
                            self.traffic_metrics.save_data_to_csv(filename=f"results/Three_phase_inter/{self.algo_name}.csv")
                    except:
                        pass
                        
                    print(f"✅ No more vehicles, stopping phase early.")
                    return True  # -> Báo hiệu STOP sớm cho hàm step

                # 4.Chạy 1 bước mô phỏng
                traci.simulation.step()

                # 5.Xử lý xe bị kẹt (Stuck vehicle handling)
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
        """Thực hiện một bước"""
        self.total_step += 1
        
        if hasattr(self, 'label'):
            traci.switch(self.label)

        # Logic phạt nhẹ nếu đổi pha quá nhanh (giữ nguyên logic cũ của bạn)
        MIN_KEEP_STEPS = 2 
        penalty_invalid = False 
        # if self.steps_since_change < MIN_KEEP_STEPS:
        #     if action != self.current_phase_index:
        #         action = self.current_phase_index 
        #         penalty_invalid = True            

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
            new_phase_index = int(action) if isinstance(action, np.ndarray) else action

        # Lấy thời gian hiện tại
        try:
            current_time = traci.simulation.getTime()
        except:
            current_time = 0

        time_in_phase = current_time - self.last_phase_change_time
        phase_changed = (new_phase_index != self.current_phase_index)
    
        # THÊM: Nếu đổi phase, lưu duration của phase cũ
        if phase_changed and hasattr(self, 'phase_start_time'):
            try:
                current_time = traci.simulation.getTime()
                duration = current_time - self.phase_start_time
                
                # Chỉ lưu nếu duration hợp lý (>= 5s)
                if duration >= 5.0:
                    old_phase_idx = self.current_phase_index
                    self.phase_duration_history[old_phase_idx].append(duration)
                    
                    # Giới hạn history size
                    if len(self.phase_duration_history[old_phase_idx]) > 100:
                        self.phase_duration_history[old_phase_idx].pop(0)
                
                # Reset start time cho phase mới
                self.phase_start_time = current_time
            except:
                pass


        # Biến cờ check xem có cần dừng sớm không
        stop_early = False

        # --- THỰC THI HÀNH ĐỘNG ---
        try:
            if not phase_changed:
                # Giữ pha xanh: chạy simulation và hứng kết quả stop_early
                stop_early = self._run_sim_steps(self.Green_keeping_time)
            else:
                # Đổi pha: Chạy pha vàng trước
                self.apply_phase_last_time[self.current_phase_index] = current_time
                self.phase_change_count += 1
                
                traci.trafficlight.setRedYellowGreenState(
                    self.tls_id, self.yellow_phases[self.current_phase_index])
                
                stop_early = self._run_sim_steps(self.Yellow_phase_duration)
                
                # Chỉ chạy tiếp pha xanh mới nếu chưa hết xe trong pha vàng
                if not stop_early:
                    self.current_phase_index = new_phase_index
                    traci.trafficlight.setRedYellowGreenState(
                        self.tls_id, self.green_phases[self.current_phase_index])
                    
                    self.last_phase_change_time = traci.simulation.getTime()
                    
                    # Chạy pha xanh mới
                    phase_duration = self.Green_duration[self.current_phase_index]
                    stop_early = self._run_sim_steps(phase_duration)
                    
                    self.phase_durations[self.current_phase_index] = 0.0
                
        except Exception as e:
            print(f"❌ Error during simulation steps: {e}")
            return (np.zeros(65, dtype=np.float32), -500.0, True, False, 
                {"error": "simulation_failed", "simulation_time": current_time})

        # --- CẬP NHẬT TRẠNG THÁI & DONE ---
        try:
            # Lấy sim_time mới nhất sau khi chạy steps
            if traci.isLoaded():
                sim_time = traci.simulation.getTime()
            else:
                sim_time = current_time # Fallback nếu sumo chết

            # Logic Done: Dựa vào tín hiệu stop_early hoặc Timeout
            if stop_early:
                done = True
                print(f"✅ Episode finished (Early Stop - No Vehicles) at t={sim_time:.1f}s")
            elif sim_time > self.Simulation_max_time:
                done = True
                print(f"⏰ Episode done: Timeout at t={sim_time:.1f}s")
            else:
                done = False

            # Xử lý truncated
            truncated = False

            # Cập nhật các biến đếm bước
            self.phase_step_counts[action] += 1
            if phase_changed:
                self.num_step_last_action = self.steps_since_change
                self.steps_since_change = 0
            else:
                self.steps_since_change += 1 
             

            # Lấy State và Reward
            self.vehicle_detail = self.traffic_metrics._get_vehicle_detail(self.branches)
            observation = self._get_state(phase_changed)
            reward = self._calculate_reward(phase_changed, time_in_phase, done, penalty_invalid)

        except Exception as e:
            print(f"⚠️ Error getting state/reward: {e}")
            observation = np.zeros(65, dtype=np.float32) # Sửa size cho khớp obs của bạn
            reward = -500.0
            done = True
            truncated = False
            sim_time = 0

    
        
        # --- LOGGING VÀ METRICS ---
        if self.is_evaluate:


            self.traffic_metrics.sample_interval = 1
            self.traffic_metrics.update(
                        current_reward=reward, 
                        branch_metrics=self.vehicle_detail[0], 
                        traffic_metrics=self.vehicle_detail[-1]
                    )
            m = self.traffic_metrics.get_summary()
            
            if done: 
                print(f"\n🏁 Episode finished - Total Reward: {reward:.2f}")
                self.traffic_metrics.print_summary(f"RL-{self.algo_name.upper()}", m)
                self.traffic_metrics.save_data_to_csv(filename=f"results/Three_phase_inter/{self.algo_name}.csv")
            # else:
            #     current_phase = self.current_phase_index
            #     print(f"{self.total_step:<10} | {self.steps_since_change:<12} | {current_phase:<10} | {m['arrived_vehicles']:<12} | "
            #     f"{m['average_waiting_time']:<10.2f}s | {reward:<10.2f}")
        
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
            
            for phase_idx in range(self.num_phases): # Dùng self.num_phases cho linh hoạt
                throughput = self.phase_throughput.get(phase_idx, 0) if hasattr(self, 'phase_throughput') else 0
                waiting = self.phase_vehicle_max_waiting.get(phase_idx, 0.0) if hasattr(self, 'phase_vehicle_max_waiting') else 0.0
                vehicles = self.phase_total_vehicles.get(phase_idx, 0) if hasattr(self, 'phase_total_vehicles') else 0
                
                # Check bounds cho metric history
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

        info = {
            'simulation_time': current_time,
            'total_waiting_time': 0.0,
            'max_waiting_time': 0.0,
            'avg_waiting_time': 0.0,
            'total_halting': 0,
            'current_phase': self.current_phase_index,
            'phase_stats': self.get_phase_statistics()  # ✅ LUÔN gửi phase_stats
        }

        
        # Nếu có vehicle_detail, extract metrics
        if hasattr(self, 'vehicle_detail') and self.vehicle_detail:
            branch_metrics = self.vehicle_detail[0]
            traffic_metrics = self.vehicle_detail[-1]
            
            info['total_waiting_time'] = sum(b['waiting_time'] for b in branch_metrics)
            info['max_waiting_time'] = traffic_metrics['max_waiting_time']
            info['total_halting'] = sum(b['total_halting'] for b in branch_metrics)
            info['avg_waiting_time'] = traffic_metrics['avg_waiting_time']
            #print("avg_waiting_time: ", info['avg_waiting_time'], traffic_metrics['avg_waiting_time'])
        return observation, reward, done, truncated, info


    def _get_state(self, phase_changed = True):
        branch_metrics, current_branch_vehicle_ids, current_vehicle_ids, vehicle_details, phase_waiting_times, _, _, _, _, _, _ = self.vehicle_detail
        state_features = []


        # 2 giá trị từ flow metrics 
        phase_one_hot = [0] * self.num_phases # One-hot encoding pha hiện tại
        current_phase_one_hot = phase_one_hot.copy()
        current_phase_one_hot[self.current_phase_index] = 1


        state_features.extend(current_phase_one_hot) # 3 giá trị
        state_features.append(int(phase_changed))
        state_features.append(self.steps_since_change)


        # 60 giá trị từ branch metrics
        for branch_metric in branch_metrics:
            state_features.extend([
                branch_metric['vehicles'], # tổng branch số xe: 6 branch
                branch_metric['total_halting'], # tổng xe chờ < 0,1m/s
                branch_metric['waiting_time'], # thời gian đợi,tổng thời gian đợi branch
                branch_metric['speed'],
                branch_metric['max_wait']
            ])
        

        observation = np.array(state_features, dtype=np.float32)
        
        #print(f"🔍 Observation features (len={len(observation)})")

        return observation 

    def _calculate_reward(self, phase_changed=None, time_in_phase=None, done=False, penalty_invalid=False):
        """
        Reward V3 - GIẢM DAO ĐỘNG, tăng ổn định
        
        Cải tiến:
        1. Tăng STABILITY_BONUS để khuyến khích giữ phase lâu hơn
        2. Thêm CONSISTENCY_BONUS khi duration gần target
        3. Giảm PHASE_CHANGE_PENALTY để không quá khắt khe
        4. Smooth hóa max_wait penalty
        """
        
        # ========================================
        # REWARD COMPONENTS (TĂNG stability)
        # ========================================
        THROUGHPUT_REWARD = 1.0
        
        # ✅ TĂNG từ 0.5 → 0.8 (khuyến khích giữ phase mạnh hơn)
        STABILITY_BONUS = 10
        
        # ✅ TĂNG từ 5.0 → 8.0 (bonus lớn hơn khi đạt target)
        OPTIMAL_DURATION_BONUS = 8.0
        
        # ✅ THÊM: Bonus mới cho consistency
        CONSISTENCY_BONUS = 3.0  # Khi duration gần với avg của phase
        
        REDUCE_WAIT_BONUS = 3.0
        
        # ========================================
        # PENALTY COMPONENTS (GIẢM khắt khe)
        # ========================================
        WAITING_TIME_PENALTY = -0.0005
        
        # Max wait penalty - SMOOTH hơn
        MAX_WAIT_THRESHOLD_1 = 100.0   # Tăng từ 60 → 90s (dễ dãi hơn)
        MAX_WAIT_PENALTY_1 = -0.01    # Giảm từ -0.05 → -0.03
        
        MAX_WAIT_THRESHOLD_2 = 200.0
        MAX_WAIT_PENALTY_2 = -0.2    # Giảm từ -0.2 → -0.15
        
        MAX_WAIT_THRESHOLD_3 = 400.0
        MAX_WAIT_PENALTY_3 = -0.4     # Giảm từ -0.4 → -0.3
        
        EMPTY_TIME_PENALTY = -2.0
        HALTING_PENALTY = -0.2
        
        # ✅ GIẢM phase change penalty
        PHASE_CHANGE_PENALTY_BASE = -8.0      # Giảm từ -8.0 → -5.0
        EARLY_CHANGE_MULTIPLIER = 3.0         # Giảm từ 3.0 → 2.0
        
        MIN_PHASE_DURATION = 5
        VERY_EARLY_CHANGE_PENALTY = -20.0     # Giảm từ -20.0 → -15.0
        
        # ========================================
        # TARGET DURATIONS (cho consistency bonus)
        # ========================================
        PHASE_TARGET_DURATIONS = {
            0: 40.0,  # Pha Chính: target 30s
            1: 20.0,  # Pha Phụ: target 22s
            2: 15.0   # Pha Rẽ Trái: target 20s
        }
        
        # Initialize variables
        stable_reward = 0.0
        optimal_duration_bonus = 0.0
        consistency_bonus = 0.0  # ✅ THÊM biến mới
        penalty_waiting_time = 0.0
        empty_penalty = 0.0
        halting_penalty = 0.0
        phase_changed_penalty = 0.0
        max_waiting_penalty = 0.0
        reward_throughput = 0.0
        
        max_waiting = 0.0
        total_halting = 0
        num_throughput_vehicle = 0

        try:
            if not hasattr(self, "empty_time"):
                self.empty_time = 0.0

            # Lấy thông tin xe
            branch_metrics, _, current_vehicle_ids, vehicle_details, phase_waiting_times, \
            current_phase_vehicle_ids, total_wait_time, _, total_halting_depth, total_lane_length, _ = self.vehicle_detail

            # ========================================
            # 1. PHASE CHANGE PENALTY (GIẢM khắt khe)
            # ========================================
            if phase_changed:
                if self.steps_last_step_phase <= MIN_PHASE_DURATION:
                    phase_changed_penalty = VERY_EARLY_CHANGE_PENALTY
                elif self.steps_last_step_phase <= 7:
                    severity = (7 - self.steps_last_step_phase)
                    phase_changed_penalty = PHASE_CHANGE_PENALTY_BASE * (1 + severity * EARLY_CHANGE_MULTIPLIER)
                elif self.steps_last_step_phase <= 11:
                    phase_changed_penalty = PHASE_CHANGE_PENALTY_BASE
                else:
                    # ✅ GIẢM penalty khi đổi sau 30s
                    phase_changed_penalty = PHASE_CHANGE_PENALTY_BASE * 0.3  # Giảm từ 0.5 → 0.3
            
            # ========================================
            # 2. STABILITY BONUS (TĂNG mạnh)
            # ========================================
            if not phase_changed:
                if self.steps_since_change <= 5:
                    penal_steps = 5 - self.steps_since_change 
                    stable_reward = -STABILITY_BONUS * penal_steps
                    stable_reward = max(stable_reward, -50.0)  # Tăng cap từ 20 → 25

                if self.steps_since_change > 5:
                    bonus_steps = self.steps_since_change - 3
                    stable_reward = STABILITY_BONUS * bonus_steps
                    stable_reward = min(stable_reward, 25.0)  # Tăng cap từ 20 → 25
                
                # Optimal duration bonus (20-40s)
                if 20 <= self.steps_since_change <= 40:
                    distance_from_optimal = abs(30 - self.steps_since_change)
                    optimal_factor = 1.0 - (distance_from_optimal / 10.0)
                    optimal_duration_bonus = OPTIMAL_DURATION_BONUS * optimal_factor
            
            # ========================================
            # 3. ✅ CONSISTENCY BONUS (MỚI)
            # ========================================
            # Tính average duration của phase hiện tại
            if phase_changed and hasattr(self, 'phase_duration_history'):
                old_phase_idx = self.previous_phase if hasattr(self, 'previous_phase') else self.current_phase_index
                history = self.phase_duration_history.get(old_phase_idx, [])
                
                if len(history) >= 3:  # Cần ít nhất 3 mẫu
                    avg_duration = np.mean(history[-5:])  # Trung bình 5 lần gần nhất
                    target_duration = PHASE_TARGET_DURATIONS.get(old_phase_idx, 25.0)
                    
                    # Tính độ lệch so với target
                    deviation = abs(self.steps_last_step_phase * 5 - target_duration)
                    
                    # Bonus tỷ lệ nghịch với độ lệch
                    if deviation < 5.0:  # Chênh < 5s
                        consistency_factor = (5.0 - deviation) / 5.0
                        consistency_bonus = CONSISTENCY_BONUS * consistency_factor
                        
                        # Extra bonus nếu rất gần target (chênh < 2s)
                        if deviation < 2.0:
                            consistency_bonus *= 1.5
            
            # ========================================
            # 4. THROUGHPUT REWARD
            # ========================================
            # ✅ TĂNG weight cho Pha Chính
            throughput_multiplier = 1.2 if self.current_phase_index == 0 else 1.0

            if hasattr(self, 'last_vehicle_ids'):
                vehicles_passed_set = self.last_vehicle_ids[self.current_phase_index] - \
                                    current_phase_vehicle_ids[self.current_phase_index]
                num_throughput_vehicle = len(vehicles_passed_set)
                reward_throughput = num_throughput_vehicle * THROUGHPUT_REWARD * throughput_multiplier

            # ========================================
            # 5. MAX WAITING TIME PENALTY (SMOOTH hơn)
            # ========================================
            total_wait = 0
            for phase_idx in range(3):
                if len(phase_waiting_times[phase_idx]) > 0:
                    phase_max = max(phase_waiting_times[phase_idx])
                    if max_waiting < phase_max:
                        max_waiting = phase_max

                current_total_wait = sum(phase_waiting_times[phase_idx])
                total_wait += current_total_wait 
                
                if current_total_wait > 8000:
                    total_wait += (current_total_wait - 8000) * 2

            # ✅ SMOOTH penalty (dễ dãi hơn ở các ngưỡng thấp)
            if max_waiting > MAX_WAIT_THRESHOLD_1:
                exceed_1 = min(max_waiting - MAX_WAIT_THRESHOLD_1, 
                            MAX_WAIT_THRESHOLD_2 - MAX_WAIT_THRESHOLD_1)
                max_waiting_penalty += exceed_1 * MAX_WAIT_PENALTY_1
                
            if max_waiting > MAX_WAIT_THRESHOLD_2:
                exceed_2 = min(max_waiting - MAX_WAIT_THRESHOLD_2,
                            MAX_WAIT_THRESHOLD_3 - MAX_WAIT_THRESHOLD_2)
                max_waiting_penalty += exceed_2 * MAX_WAIT_PENALTY_2
                
            if max_waiting > MAX_WAIT_THRESHOLD_3:
                exceed_3 = max_waiting - MAX_WAIT_THRESHOLD_3
                max_waiting_penalty += exceed_3 * MAX_WAIT_PENALTY_3

            # Bonus khi giảm được max_wait
            if not hasattr(self, "old_wait"):
                self.old_wait = 0
                
            if max_waiting < self.old_wait:
                reduction = self.old_wait - max_waiting
                reduction_bonus = REDUCE_WAIT_BONUS * (reduction / 30.0)
                max_waiting_penalty += reduction_bonus

            self.old_wait = max_waiting
            max_waiting_penalty = np.clip(max_waiting_penalty, -80, 30)

            # ========================================
            # 6. TOTAL WAITING TIME PENALTY
            # ========================================
            raw_total_wait = total_wait * WAITING_TIME_PENALTY
            total_wait_pen = np.clip(raw_total_wait, -50, 0)
            penalty_waiting_time = total_wait_pen + max_waiting_penalty

            # ========================================
            # 7. HALTING PENALTY
            # ========================================
            total_halting = sum([b['total_halting'] for b in branch_metrics])
            
            if not hasattr(self, "old_total_halting"):
                self.old_total_halting = 0

            if total_halting > 40:
                halting_penalty = (total_halting - 40) * HALTING_PENALTY
                
            if total_halting < self.old_total_halting:
                halting_penalty += 0.5

            self.old_total_halting = total_halting

            # ========================================
            # 8. EMPTY PHASE PENALTY
            # ========================================
            vehicles_in_green_phase = 0
            vehicles_in_red_phases = 0
            
            for branch in branch_metrics:
                if not branch["branch_idx"].startswith("sub"):
                    if branch["phase_idx"] == self.current_phase_index:
                        vehicles_in_green_phase += branch["vehicles"]
                    else:
                        vehicles_in_red_phases += branch["vehicles"]

            if vehicles_in_green_phase < 1 and vehicles_in_red_phases > 0:
                self.empty_time += 1
            else:
                self.empty_time = 0.0

            empty_penalty = min(self.empty_time, 20) * EMPTY_TIME_PENALTY

            # ========================================
            # 9. FINAL REWARD CALCULATION
            # ========================================
            total_bonus = (reward_throughput + 
                        stable_reward + 
                        optimal_duration_bonus + 
                        consistency_bonus)  # ✅ THÊM consistency bonus
            
            total_penalty = (penalty_waiting_time + 
                            empty_penalty + 
                            phase_changed_penalty +
                            halting_penalty)
            
            total_reward = total_penalty + total_bonus

            # ========================================
            # 10. LOGGING
            # ========================================
            current_time = traci.simulation.getTime()
            
            if self.log_each_step or done:
                total_color = Col.GREEN if total_reward >= 0 else Col.RED
                max_wait_color = Col.GREEN if max_waiting_penalty >= 0 else Col.RED
                halt_color = Col.GREEN if halting_penalty >= 0 else Col.RED
                stable_color = Col.GREEN if stable_reward > 0 else Col.RESET
                optimal_color = Col.GREEN if optimal_duration_bonus > 0 else Col.RESET
                consistency_color = Col.GREEN if consistency_bonus > 0 else Col.RESET
                
                print(f"{Col.CYAN}{'-'*70}{Col.RESET}")
                print(f" 📊 {Col.BOLD}Step Analysis{Col.RESET}")
                print(f"    Time: {Col.YELLOW}{current_time:.1f}s{Col.RESET} | "
                    f"Phase: {Col.YELLOW}{self.current_phase_index}{Col.RESET} | "
                    f"Steps held: {Col.YELLOW}{self.steps_since_change}{Col.RESET} | "
                    f"Last duration: {Col.YELLOW}{self.steps_last_step_phase}s{Col.RESET}")
                
                print(f"\n    {Col.BOLD}🚗 Traffic State:{Col.RESET}")
                print(f"      Halted:      {Col.YELLOW}{int(total_halting):>4}{Col.RESET} vehs")
                print(f"      Total Wait:  {Col.YELLOW}{total_wait:>8.1f}{Col.RESET}s")
                print(f"      Max Wait:    {Col.YELLOW}{max_waiting:>8.1f}{Col.RESET}s")
                print(f"      Empty Time:  {Col.YELLOW}{int(self.empty_time):>4}{Col.RESET} steps")
                print(f"      Throughput:  {Col.YELLOW}{int(num_throughput_vehicle):>4}{Col.RESET} vehs")

                print(f"\n    {Col.BOLD}💰 Reward Breakdown:{Col.RESET}")
                print(f"      {Col.GREEN}[✓]{Col.RESET} Throughput:      {Col.GREEN}+{reward_throughput:>7.2f}{Col.RESET}")
                print(f"      {stable_color}[✓]{Col.RESET} Stability:       {stable_color}+{stable_reward:>7.2f}{Col.RESET}")
                print(f"      {optimal_color}[✓]{Col.RESET} Optimal Duration:{optimal_color}+{optimal_duration_bonus:>7.2f}{Col.RESET}")
                print(f"      {consistency_color}[✓]{Col.RESET} Consistency:     {consistency_color}+{consistency_bonus:>7.2f}{Col.RESET}")
                print(f"      {Col.RED}[✗]{Col.RESET} Phase Change:    {Col.RED}{phase_changed_penalty:>7.2f}{Col.RESET}")
                print(f"      {halt_color}[✗]{Col.RESET} Halting:         {halt_color}{halting_penalty:>7.2f}{Col.RESET}")
                print(f"      {Col.RED}[✗]{Col.RESET} Total Wait:      {Col.RED}{total_wait_pen:>7.2f}{Col.RESET}")
                print(f"      {max_wait_color}[✗]{Col.RESET} Max Wait:        {max_wait_color}{max_waiting_penalty:>7.2f}{Col.RESET}")
                print(f"      {Col.RED}[✗]{Col.RESET} Empty Phase:     {Col.RED}{empty_penalty:>7.2f}{Col.RESET}")

                print(f"\n    {Col.CYAN}{'-'*30}{Col.RESET}")
                print(f"    🏆 {Col.BOLD}TOTAL:{Col.RESET} {total_color}{total_reward:>10.2f}{Col.RESET}")
                print(f"{Col.CYAN}{'-'*70}{Col.RESET}\n")

            # Cập nhật tracking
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