import traci
import numpy as np 
import csv
import os

class TrafficMetrics:
    """Thu thập metrics - CỘNG DỒN (CUMULATIVE) theo thời gian"""
    def __init__(self, sample_interval=10):
        # Track vehicles completed
        self.completed_waiting_times = []  
        self.completed_travel_times = []   
        
        # Track active vehicles
        self.vehicle_spawn_times = {}      
        self.vehicle_waiting_cache = {}    
        self.previous_arrived_count = 0
        
        # Sampling config
        self.sample_interval = sample_interval 
        self.step_count = 0
        self.total_departed = 0
        self.total_arrived = 0

        # --- [MỚI] Các biến để cộng dồn (Accumulators) ---
        self.cum_total_wait = 0.0   # Tổng thời gian chờ tích lũy từ đầu game
        self.cum_halting = 0        # Tổng số lần xe dừng tích lũy
        self.cum_reward = 0.0       # Tổng Reward tích lũy
        
        # --- List lưu lịch sử (để vẽ biểu đồ) ---
        self.history_time = []
        self.history_step = []       # Lưu bước thời gian tương ứng
        self.history_avg_wait = []   # Trung bình wait (Snapshot tại thời điểm đó)
        self.history_total_wait = [] # Tổng wait (TÍCH LŨY)
        self.history_halting = []    # Halting (TÍCH LŨY)
        self.history_rewards = []    # Reward (TÍCH LŨY)
        self.history_snapshot_halting = []
        self.history_snapshot_waiting = []

        self.history_snapshot_max_waiting = []

    def update(self, current_reward=0.0, branch_metrics = None, traffic_metrics = None):
        """
        Cập nhật metrics.
        """
        self.step_count += 1
        current_time = traci.simulation.getTime()
  
        if current_reward is not None:
            self.cum_reward += current_reward       # Cộng dồn reward

        # 3. Lưu vào List lịch sử
        self.history_time.append(current_time)
        self.history_step.append(self.step_count)
        self.history_avg_wait.append(traffic_metrics['avg_waiting_time']) # Avg giữ nguyên snapshot để theo dõi biến động
        self.history_total_wait.append(self.cum_total_wait) # <-- Lưu giá trị tích lũy
        self.history_halting.append(self.cum_halting)       # <-- Lưu giá trị tích lũy
        self.history_rewards.append(self.cum_reward)        # <-- Lưu giá trị tích lũy
        self.history_snapshot_halting.append(sum([branch["total_halting"] for branch in branch_metrics]))
        self.history_snapshot_waiting.append(sum([branch['waiting_time'] for branch in branch_metrics]))
        self.history_snapshot_max_waiting.append(traffic_metrics['max_waiting_time'])


    def _get_vehicle_detail(self, branches):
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
        
        branch_halting_depths = {}  
        main_branch_lengths = {}    

        # branch_halting_count = [] # Unused in snippet

        for branche in branches:
            max_waiting_time_per_branch = 0
            # Lấy chuỗi chứa các ID (có thể là lane hoặc edge)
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
                try:
                    branch_idx = branch_index_dict[key.split("sub_")[-1]] 
                    phase_idx = phase_idx_convert[branch_idx]
                except KeyError:
                    # Fallback nếu không tìm thấy key cha, tránh crash
                    phase_idx = 0

            # Collect metrics PER LANE
            lane_vehicle_counts = []
            lane_halting_counts = []
            lane_speeds = []
            
            total_wait_time_per_branch = []
            total_wait_time_per_lane = 0.0
            total_vehicles = 0
            total_halting = 0
            total_speed = 0.0

            max_halting_distance = 0.0
            lane_length_for_main = 0.0 

            # ⭐ UPDATE: Xử lý linh hoạt cả Edge ID và Lane ID
            target_lanes = []
            raw_ids = edge_group_string.split()
            
            for raw_id in raw_ids:
                try:
                    if "_" not in raw_id:
                        # Kiểm tra xem raw_id có phải là Edge không bằng cách lấy số lane
                        # Nếu là Edge, hàm này trả về số int, nếu là Lane, nó sẽ throw TraCIException
                        num_lanes = traci.edge.getLaneNumber(raw_id)
                        # Nếu thành công -> Là Edge -> Bung ra các lane con (vd: edge_0, edge_1)
                        target_lanes.extend([f"{raw_id}_{i}" for i in range(num_lanes)])
                    else: 
                        target_lanes.append(raw_id)
                except (traci.TraCIException, Exception):
                    # Nếu lỗi -> Không phải Edge (hoặc ID sai), giả định nó là Lane ID cụ thể
                    target_lanes.append(raw_id)

            # ⭐ Chạy vòng lặp qua danh sách Lane đã được chuẩn hóa
            for lane_id in target_lanes:
                try:
                    vehs = traci.lane.getLastStepVehicleNumber(lane_id)
                    halt = traci.lane.getLastStepHaltingNumber(lane_id)
                    speed = traci.lane.getLastStepMeanSpeed(lane_id)
                    lane_length = traci.lane.getLength(lane_id)

                    if not key in total_lane_length:
                        total_lane_length[key] = lane_length

                    lane_vehicle_counts.append(vehs)
                    lane_halting_counts.append(halt)
                    lane_speeds.append(speed)

                    if lane_length_for_main == 0.0:
                        lane_length_for_main = lane_length

                    total_vehicles += vehs
                    total_halting += halt
                    if vehs > 0:
                        total_speed += speed * vehs
                    
                    veh_ids = traci.lane.getLastStepVehicleIDs(lane_id)
                    if not key.startswith("sub"):
                        current_vehicle_ids.update(veh_ids)
                        current_branch_vehicle_ids[branch_idx].update(veh_ids)
                        current_phase_vehicle_ids[phase_idx].update(veh_ids)
                    
                    # TÍNH HALTING DEPTH
                    for veh_id in veh_ids:
                        try:
                            lane_pos = traci.vehicle.getLanePosition(veh_id)
                            distance_to_junction = lane_length - lane_pos
                            speed_v = traci.vehicle.getSpeed(veh_id)
                            
                            if speed_v < 0.1: 
                                if key.startswith("sub"):
                                    main_key = key.replace("sub_", "")
                                    if main_key in main_branch_lengths:
                                        distance_to_junction += main_branch_lengths[main_key]
                                
                                if distance_to_junction > max_halting_distance:
                                    max_halting_distance = distance_to_junction
                            
                            waiting_time = traci.vehicle.getAccumulatedWaitingTime(veh_id)
                            
                            if max_waiting_time < waiting_time:
                                max_waiting_time = waiting_time

                            if max_waiting_time_per_branch < waiting_time:
                                max_waiting_time_per_branch = waiting_time

                            total_wait_time_per_lane += waiting_time
                            total_wait_time += (waiting_time/ 40) ** 1.8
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
                    # Bỏ qua nếu ID không hợp lệ trong simulation
                    continue
            
            # Lưu chiều dài main branch
            if not key.startswith("sub") and lane_length_for_main > 0:
                main_branch_lengths[key] = lane_length_for_main
            
            # Lưu halting depth
            if key.startswith("sub"):
                main_key = key.replace("sub_", "")
                if main_key in branch_halting_depths:
                    branch_halting_depths[main_key] = max(
                        branch_halting_depths[main_key], 
                        max_halting_distance
                    )
                else:
                    branch_halting_depths[main_key] = max_halting_distance
            else:
                if key not in branch_halting_depths:
                    branch_halting_depths[key] = max_halting_distance
                else:
                    branch_halting_depths[key] = max(
                        branch_halting_depths[key],
                        max_halting_distance
                    )

            max_vehicles = max(lane_vehicle_counts) if lane_vehicle_counts else 0
            max_halting = max(lane_halting_counts) if lane_halting_counts else 0
            avg_speed = total_speed / total_vehicles if total_vehicles > 0 else 0.0
            
            # Tính toán reward factors
            speed_factor = 1.0 - (avg_speed / 15.0) if avg_speed < 15.0 else 0.0
            load_factor = (max_vehicles * 0.4 + 
                        max_halting * 0.4 + 
                        speed_factor * 0.2)
            
            branch_metrics.append({
                'branch_idx': key,
                'vehicles': max_vehicles,
                'halting': max_halting,
                'phase_idx': phase_idx,
                'waiting_time': sum(total_wait_time_per_branch),
                'speed': avg_speed,
                'load': min(load_factor, 2.0),
                'max_wait' : max_waiting_time_per_branch,
                "total_halting" : sum(lane_halting_counts),
            })
            
            branch_idx += 1

        total_halting_depth = sum(branch_halting_depths.values())
        
        # Tính Average Waiting Time
        avg_wait_time = 0
        count = 0  # Reset count trước khi tính trung bình
        for phase in phase_waiting_times.values():
            for wait_time in phase:
                count += 1
                avg_wait_time += 1/count * (wait_time - avg_wait_time)

        traffic_metrics = {
            "avg_waiting_time": avg_wait_time,
            "max_waiting_time": max_waiting_time,
        }

        return [
            branch_metrics, 
            current_branch_vehicle_ids, 
            current_vehicle_ids, 
            vehicle_details, 
            phase_waiting_times, 
            current_phase_vehicle_ids, 
            total_wait_time,
            branch_halting_depths, 
            total_halting_depth, 
            total_lane_length,
            traffic_metrics
        ]

    def get_summary(self):
        """Lấy tóm tắt metrics"""
        sim_time = traci.simulation.getTime()
        vehicles_active = len(traci.vehicle.getIDList())
        
        avg_waiting_time = 0.0
        avg_travel_time = 0.0
        total_waiting_time = 0.0
        
        if len(self.completed_waiting_times) > 0:
            total_waiting_time = sum(self.completed_waiting_times)
            avg_waiting_time = total_waiting_time / len(self.completed_waiting_times)
        
        if len(self.completed_travel_times) > 0:
            avg_travel_time = sum(self.completed_travel_times) / len(self.completed_travel_times)
        
        return {
            "simulation_time": sim_time,
            "total_waiting_time": total_waiting_time,
            "average_waiting_time": avg_waiting_time,
            "average_travel_time": avg_travel_time,
            "vehicles_active": vehicles_active,
            "departed_vehicles": self.total_departed,
            "arrived_vehicles": self.total_arrived,
            "completed_count": len(self.completed_waiting_times),
            "step_count": self.step_count,
            "cumulative_reward": self.cum_reward # Thêm vào summary
        }
    
    
    def print_summary(self, mode="Baseline", metrics = None):
        if not metrics:
            metrics = self.get_summary()
        
        print(f"\n{'='*70}")
        print(f"SIMULATION SUMMARY - {mode.upper()}")
        print(f"{'='*70}")
        print(f"Total Simulation Time:    {metrics['simulation_time']:.1f}s")
        print(f"Total Steps:              {metrics['step_count']}")
        print(f"Cumulative Reward:        {metrics['cumulative_reward']:.2f}") # In ra tổng reward
        print(f"Total Vehicles Spawned:   {metrics['departed_vehicles']}")
        print(f"Vehicles Arrived:         {metrics['arrived_vehicles']}")
        
        print(f"\n--- Completed Journey Metrics (n={metrics['completed_count']}) ---")
        print(f"Avg Waiting Time:         {metrics['average_waiting_time']:.2f}s")
        print(f"Avg Travel Time:          {metrics['average_travel_time']:.2f}s")
        print(f"{'='*70}\n")


    def save_data_to_csv(self, filename="simulation_metrics.csv"):
        """Lưu data tích lũy ra CSV"""

        os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else ".", exist_ok=True)
        
        try:
            with open(filename, mode='w', newline='') as file:
                writer = csv.writer(file)
                # Header: Lưu ý các cột giờ là Cumulative (Tích lũy)
                writer.writerow(["time", 'Step', 'Avg_Wait_Snapshot', 'Cumulative_Total_Wait',\
                                  'Cumulative_Halting', 'Cumulative_Reward',\
                                  "snapshot_halting", "snapshot_waiting", "snap_max_wait"])
                
                data_rows = zip(self.history_time,
                                self.history_step,
                                self.history_avg_wait, 
                                self.history_total_wait, 
                                self.history_halting, 
                                self.history_rewards,
                                self.history_snapshot_halting,
                                self.history_snapshot_waiting,
                                self.history_snapshot_max_waiting)
                
                for time, step, avg, cum_total, cum_halt, cum_rew, snap_halt, snap_wait, snap_max_wait in data_rows:
                    writer.writerow([time, step, avg, cum_total, cum_halt, cum_rew, snap_halt, snap_wait, snap_max_wait])
                    
            print(f"✅ Đã lưu dữ liệu metrics (Tích lũy) vào file: {filename}")
            
        except Exception as e:
            print(f"❌ Lỗi khi lưu file CSV: {e}")