import traci
import gymnasium as gym
from sumolib import checkBinary
import numpy as np
import os
class TrafficEnvironment(gym.Env):
    def __init__(self, config_file='SumoCfg/cross.sumocfg', step_length=0.1, gui=True, delay=0, route_file=None):
        super().__init__()
        self.config_file = config_file
        self.step_length = step_length
        self.gui = gui
        self.delay = delay
        self.route_file = route_file

        self.action_space = gym.spaces.Discrete(4)  # actions: 0..3 -> phases 0,2,4,6
        # observation = [queue_lengths(16) + vehicle_counts(16) + waiting_times(16)
        #                + current_phase_one_hot(8) + rt(1)] = 57 features
        self.observation_space = gym.spaces.Box(low=0, high=np.inf, shape=(57,), dtype=np.float32)

        self.tls_id = "C"
        self.green_phases = [0, 2, 4, 6]
        self.current_phase = 0
        self.current_step = 0
        # Thời gian (giây) mà pha xanh hiện tại đã được duy trì
        self.rt = 0.0
        # Lưu queue_lengths và vehicle_counts trước đó để so sánh
        self.prev_queue_lengths = None
        self.prev_vehicle_counts = None

        self.S1 = ['S1mp_to_C_0', 'S1_to_C_0',]
        self.S2 = ['S1mp_to_C_1', 'S1_to_C_1',]
        self.S3 = ['Smp2_to_C_0', 'Smp1_to_Smp2_0']
        self.S4 = ['Smp2_to_C_1', 'Smp1_to_Smp2_1']
        self.S5 = ['Smp2_to_C_2', 'Smp1_to_Smp2_2']
        self.S6 = ['Smp2_to_C_3', 'Smp1_to_Smp2_3']

        self.N1 = ['N1mp_to_C_0', 'N1_to_C_0',]  
        self.N2 = ['N1mp_to_C_1', 'N1_to_C_1',]
        self.N3 = ['Nmp2_to_C_0', 'Nmp1_to_Nmp2_0']
        self.N4 = ['Nmp2_to_C_1', 'Nmp1_to_Nmp2_1']
        self.N5 = ['Nmp2_to_C_2', 'Nmp1_to_Nmp2_2']
        self.N6 = ['Nmp2_to_C_3', 'Nmp1_to_Nmp2_3']
        self.W1 = ['Wmp_to_C_0', 'W_to_C_0']
        self.W2 = ['Wmp_to_C_1', 'W_to_C_1']

        self.E1 = ['Emp_to_C_0', 'E_to_C_0', 'E2mp_to_E_0', 'E2_to_E_0']
        self.E2 = ['Emp_to_C_1', 'E_to_C_1', 'E2mp_to_E_1', 'E2_to_E_1']

        self.lane_groups = {
            "S1": self.S1, "S2": self.S2, "S3": self.S3, "S4": self.S4, "S5": self.S5, "S6": self.S6,
            "N1": self.N1, "N2": self.N2, "N3": self.N3, "N4": self.N4, "N5": self.N5, "N6": self.N6,
            "W1": self.W1, "W2": self.W2,
            "E1": self.E1, "E2": self.E2,
        }

    def _init_sumo(self):
        binary = checkBinary('sumo-gui' if self.gui else 'sumo')
        args = [binary, "-c", self.config_file, "--start", "--quit-on-end"]
        # args = [binary, "-c", self.config_file, "--start"]
        # Giảm tối đa log / thông báo của SUMO ra terminal
        # - không in cảnh báo
        # - không in log mỗi bước
        # - không in thống kê cuối simulation
        # - không in toàn bộ danh sách option
        # - tắt chế độ verbose
        args += [
            "--no-warnings",          # tắt warning
            "--no-step-log",          # tắt step-log
            "--no-duration-log",      # tắt Performance/Statistics summary
            "--verbose", "false",     # tắt verbose
            "--print-options", "false",  # không in danh sách Options set
            "--waiting-time-memory", "10000", # tăng memory cho waiting time
        ]



        if self.step_length is not None:
            args += ["--step-length", str(self.step_length)]
        if self.delay is not None:
            args += ["--delay", str(self.delay)]
        if self.route_file is not None:
            args += ["--route-files", self.route_file]
        return args
    
    def _close_sumo(self):
        try:
            if traci.isLoaded():    
                traci.close()
        except traci.TraCIException:
            pass
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._close_sumo()
        traci.start(self._init_sumo())
        self.current_step = 0
        self.current_phase = traci.trafficlight.getPhase(self.tls_id)
        # Khi reset, thời gian pha xanh hiện tại bắt đầu lại từ 0
        self.rt = 0.0
        # Khởi tạo giá trị trước đó
        prev_queue = self._get_queue_length()
        prev_vehicle = self._get_vehicle_count()
        self.prev_queue_lengths = np.array(prev_queue, dtype=np.float32)
        self.prev_vehicle_counts = np.array(prev_vehicle, dtype=np.float32)
        observation = self._get_observation()
        return observation, {}
    
    def step(self, action):
        """
        Mỗi step môi trường:
        - Nếu action yêu cầu pha xanh khác hiện tại: chạy một khoảng Đèn Vàng (không tính vào rt),
          sau đó chuyển sang pha xanh mới và reset rt = 0.
        - Dù có đổi pha hay không, chạy mô phỏng thêm một khoảng ở pha xanh hiện tại và
          cộng thời gian đó vào rt.
        """
        duration_green = 5  # thời gian (giây) mỗi bước ở pha xanh

        # Lấy queue_lengths và vehicle_counts trước khi chạy phase
        prev_queue = self._get_queue_length()
        prev_vehicle = self._get_vehicle_count()
        prev_queue_array = np.array(prev_queue, dtype=np.float32)
        prev_vehicle_array = np.array(prev_vehicle, dtype=np.float32)

        changed_phase = False
        if action*2 != self.current_phase:
            changed_phase = True
            # --- Bắt đầu quá trình Chuyển tiếp (Đèn Vàng: 5s) ---
            self.current_phase = (self.current_phase+1) % 8
            traci.trafficlight.setPhase(self.tls_id, self.current_phase)
            # Chạy mô phỏng 5 giây Đèn Vàng (không tính vào rt)
            self._run_step(duration_green)
            # --- Chuyển sang Pha Xanh Mới ---
            self.current_phase = action * 2
            # Reset thời gian pha xanh vì vừa đổi sang pha mới
            self.rt = 0.0
        
        traci.trafficlight.setPhase(self.tls_id, self.current_phase)

        # Chạy mô phỏng ở pha xanh hiện tại và cộng thời gian vào rt
        self._run_step(duration_green)
        self.rt += duration_green
        
        observation = self._get_observation()
        
        # Lấy queue_lengths và vehicle_counts sau khi chạy phase (chưa normalize)
        current_queue = np.array(self._get_queue_length(), dtype=np.float32)
        current_vehicle = np.array(self._get_vehicle_count(), dtype=np.float32)
        
        # Kiểm tra xem tất cả các giá trị trong cụm phase có bằng nhau không
        phase_unchanged = self._check_phase_unchanged(
            prev_queue_array, prev_vehicle_array, 
            current_queue, current_vehicle, 
            self.current_phase
        )

        reward = self._calculate_reward(observation, changed_phase, self.rt>120, phase_unchanged) # 120s is the maximum time of a green phase
        done = traci.simulation.getMinExpectedNumber() == 0
        info = (observation,phase_unchanged)
        # info = observation
        # Cập nhật giá trị trước đó cho lần sau
        self.prev_queue_lengths = current_queue
        self.prev_vehicle_counts = current_vehicle
        
        observation = np.concatenate(observation, axis=0)  # flatten the observation for the agent
        return observation, reward, done, info



    # ===== Helpers =====
    def _run_step(self, duration=5):
        '''
        This function runs the SUMO simulation for a given duration (in seconds) by repeatedly calling traci.simulationStep().
        The main purpose is to prevent the agent from switching traffic light phases too rapidly, 
        ensuring a minimum time interval between decisions. It can also be used to simulate yellow (transitional) phase durations.
        '''
        for _ in range(int(duration / self.step_length)):
            traci.simulationStep()       

    def _get_queue_length(self):


        queue_lengths = {key: 0 for key in self.lane_groups.keys()}

        for key, lanes in self.lane_groups.items():
            for lane in lanes:
                queue_lengths[key] += traci.lane.getLastStepHaltingNumber(lane)

        return (
            queue_lengths["S1"], queue_lengths["S2"], queue_lengths["S3"], queue_lengths["S4"],
            queue_lengths["S5"], queue_lengths["S6"],
            queue_lengths["N1"], queue_lengths["N2"], queue_lengths["N3"], queue_lengths["N4"],
            queue_lengths["N5"], queue_lengths["N6"],
            queue_lengths["W1"], queue_lengths["W2"],
            queue_lengths["E1"], queue_lengths["E2"],
        )
    # def _get_waiting_time(self):
    #     """
    #     Tính tổng waiting time (thời gian chờ) trên từng nhóm làn
    #     S1..S6, N1..N6, W1..W2, E1..E2 dựa trên các lane đã khai báo.
    #     Dùng chỉ số waiting time của SUMO (tính bằng giây) tại step hiện tại.
    #     """
    #     waiting_times = {key: 0.0 for key in self.lane_groups.keys()}

    #     for key, lanes in self.lane_groups.items():
    #         for lane in lanes:
    #             # SUMO: tổng thời gian (s) mà các xe trên làn này đã chờ
    #             waiting_times[key] += traci.lane.getWaitingTime(lane)

    #     return (
    #         waiting_times["S1"], waiting_times["S2"], waiting_times["S3"], waiting_times["S4"],
    #         waiting_times["S5"], waiting_times["S6"],
    #         waiting_times["N1"], waiting_times["N2"], waiting_times["N3"], waiting_times["N4"],
    #         waiting_times["N5"], waiting_times["N6"],
    #         waiting_times["W1"], waiting_times["W2"],
    #         waiting_times["E1"], waiting_times["E2"],
    #     )

    def _get_vehicle_count(self):
        """
        Đếm tổng số vehicle (không chỉ xe đang dừng) trên từng nhóm làn
        S1..S6, N1..N6, W1..W2, E1..E2 dựa trên các lane đã khai báo.
        """


        vehicle_counts = {key: 0 for key in self.lane_groups.keys()}

        for key, lanes in self.lane_groups.items():
            for lane in lanes:
                # Sử dụng tổng số xe trên làn ở step hiện tại
                vehicle_counts[key] += traci.lane.getLastStepVehicleNumber(lane)

        return (
            vehicle_counts["S1"], vehicle_counts["S2"], vehicle_counts["S3"], vehicle_counts["S4"],
            vehicle_counts["S5"], vehicle_counts["S6"],
            vehicle_counts["N1"], vehicle_counts["N2"], vehicle_counts["N3"], vehicle_counts["N4"],
            vehicle_counts["N5"], vehicle_counts["N6"],
            vehicle_counts["W1"], vehicle_counts["W2"],
            vehicle_counts["E1"], vehicle_counts["E2"],
        )
    def _get_max_accumulated_waiting_time_per_lane(self):
        """
        Lấy giá trị max AccumulatedWaitingTime của từng lane group.
        Duyệt qua tất cả các lane trong mỗi group, lấy tất cả vehicle IDs,
        và tìm max accumulated waiting time trong tất cả các xe đó.
        """
        accumulated_waiting_time = {key: 0.0 for key in self.lane_groups.keys()}
        for key, lanes in self.lane_groups.items():
            max_waiting_time = 0.0
            for lane in lanes:
                try:
                    veh_ids = traci.lane.getLastStepVehicleIDs(lane)
                    if len(veh_ids) > 0:
                        # Lấy accumulated waiting time của tất cả xe trong lane này
                        for veh_id in veh_ids:
                            waiting_time = traci.vehicle.getAccumulatedWaitingTime(veh_id)
                            max_waiting_time = max(max_waiting_time, waiting_time)
                except Exception as e:
                    # Nếu có lỗi, bỏ qua lane này và tiếp tục
                    continue
            accumulated_waiting_time[key] = max_waiting_time
        return (
            accumulated_waiting_time["S1"], accumulated_waiting_time["S2"], accumulated_waiting_time["S3"], accumulated_waiting_time["S4"],
            accumulated_waiting_time["S5"], accumulated_waiting_time["S6"],
            accumulated_waiting_time["N1"], accumulated_waiting_time["N2"], accumulated_waiting_time["N3"], accumulated_waiting_time["N4"],
            accumulated_waiting_time["N5"], accumulated_waiting_time["N6"],
            accumulated_waiting_time["W1"], accumulated_waiting_time["W2"],
            accumulated_waiting_time["E1"], accumulated_waiting_time["E2"],
        )

    def _get_sum_accumulated_waiting_time_per_lane(self):
        """
        Lấy giá trị tổng (sum) AccumulatedWaitingTime của từng lane group.
        Duyệt qua tất cả các lane trong mỗi group, lấy tất cả vehicle IDs,
        và tính tổng accumulated waiting time của tất cả các xe đó.
        """
        accumulated_waiting_time = {key: 0.0 for key in self.lane_groups.keys()}
        for key, lanes in self.lane_groups.items():
            sum_waiting_time = 0.0
            for lane in lanes:
                try:
                    veh_ids = traci.lane.getLastStepVehicleIDs(lane)
                    if len(veh_ids) > 0:
                        # Lấy accumulated waiting time của tất cả xe trong lane này và cộng dồn
                        for veh_id in veh_ids:
                            waiting_time = traci.vehicle.getAccumulatedWaitingTime(veh_id)
                            sum_waiting_time += waiting_time
                except Exception as e:
                    # Nếu có lỗi, bỏ qua lane này và tiếp tục
                    continue
            accumulated_waiting_time[key] = sum_waiting_time
        return (
            accumulated_waiting_time["S1"], accumulated_waiting_time["S2"], accumulated_waiting_time["S3"], accumulated_waiting_time["S4"],
            accumulated_waiting_time["S5"], accumulated_waiting_time["S6"],
            accumulated_waiting_time["N1"], accumulated_waiting_time["N2"], accumulated_waiting_time["N3"], accumulated_waiting_time["N4"],
            accumulated_waiting_time["N5"], accumulated_waiting_time["N6"],
            accumulated_waiting_time["W1"], accumulated_waiting_time["W2"],
            accumulated_waiting_time["E1"], accumulated_waiting_time["E2"],
        )
    def _get_current_phase(self):
        one_hot_phases = np.zeros(8, dtype=np.float32)
        one_hot_phases[self.current_phase] = 1.0
        return one_hot_phases


    def _get_observation(self):
        queue_lengths = np.array(self._get_queue_length(), dtype=np.float32)
        vehicle_counts = np.array(self._get_vehicle_count(), dtype=np.float32)
        max_accumulated_waiting_time = np.array(self._get_max_accumulated_waiting_time_per_lane(), dtype=np.float32)
        # sum_accumulated_waiting_time = np.array(self._get_sum_accumulated_waiting_time_per_lane(), dtype=np.float32)
        current_phase = np.array(self._get_current_phase(), dtype=np.float32)
        rt = np.array([self.rt], dtype=np.float32)


        queue_lengths = queue_lengths / 80.0
        vehicle_counts = vehicle_counts / 80.0
        max_accumulated_waiting_time = max_accumulated_waiting_time / 120.0
        # sum_accumulated_waiting_time = np.log10(sum_accumulated_waiting_time + 1)
        # Normalize rt về [0, 1] với max = 120 giây (threshold cho penalty)
        rt = rt / 120.0

        # Trả về thêm rt như một phần của observation
        return queue_lengths, vehicle_counts, max_accumulated_waiting_time, current_phase, rt

    def _check_phase_unchanged(self, prev_queue, prev_vehicle, current_queue, current_vehicle, current_phase):
        """
        Kiểm tra xem phase đang xanh có ý nghĩa không.
        Trả về True nếu phase không có tác dụng (sẽ bị phạt nặng):
        1. Không có xe nào trong phase (tất cả vehicle = 0) -> xanh nhưng không có xe cần đi
        2. Có xe nhưng cả queue và vehicle đều không thay đổi -> xanh nhưng không giải quyết được vấn đề
        
        Mapping các lane groups với indices trong observation:
        S1(0), S2(1), S3(2), S4(3), S5(4), S6(5),
        N1(6), N2(7), N3(8), N4(9), N5(10), N6(11),
        W1(12), W2(13),
        E1(14), E2(15)
        """
        if current_phase not in self.green_phases:
            return False
        
        # Xác định các lane groups tương ứng với từng phase
        if current_phase == 0:  # phase_0 = [S1, S2, S4, S5, N1, N2, N4, N5]
            phase_indices = [0, 1, 3, 4, 6, 7, 9, 10]
        elif current_phase == 2:  # phase_2 = [S3, N3, W1, E1]
            phase_indices = [2, 8, 12, 14]
        elif current_phase == 4:  # phase_4 = [S2, S6, N2, N6]
            phase_indices = [1, 5, 7, 11]
        elif current_phase == 6:  # phase_6 = [W2, E2]
            phase_indices = [13, 15]
        else:
            return False
        
        # Kiểm tra 1: Nếu tất cả vehicle trong phase = 0 -> không có xe mà xanh -> phạt nặng
        all_vehicle_zero = True
        for idx in phase_indices:
            if current_vehicle[idx] != 0:
                all_vehicle_zero = False
                break
        
        if all_vehicle_zero:
            return True  # Không có xe mà xanh -> phạt
        
        # Kiểm tra 2: Chỉ phạt nếu TẤT CẢ các lane đều vô nghĩa
        # Một lane có ý nghĩa nếu:
        #   - queue = 0 VÀ vehicle != 0 (xe đang chạy) HOẶC
        #   - queue > 0 VÀ (queue thay đổi HOẶC vehicle thay đổi)
        # Chỉ cần 1 lane có ý nghĩa → return False (không phạt)
        # Chỉ phạt khi TẤT CẢ các lane đều vô nghĩa
        
        for idx in phase_indices:
            # Nếu queue = 0
            if current_queue[idx] == 0:
                # Nếu vehicle != 0 → xe đang chạy, lane có ý nghĩa → không phạt
                if current_vehicle[idx] != 0:
                    return False
                # Nếu vehicle = 0 → không có xe, bỏ qua lane này
                continue
            
            # Nếu queue > 0, kiểm tra xem có thay đổi không
            queue_changed = prev_queue[idx] != current_queue[idx]
            vehicle_changed = prev_vehicle[idx] != current_vehicle[idx]
            
            # Nếu có thay đổi → lane này có ý nghĩa → không phạt
            if queue_changed or vehicle_changed:
                return False
        
        # Nếu đến đây, tất cả các lane đều vô nghĩa → phạt
        # (Không có lane nào: queue=0 & vehicle!=0, và không có lane nào queue>0 & thay đổi)
        return True

    def _calculate_reward(self, observation, changed_phase: bool, rt: bool, phase_unchanged: bool):

        queue_lengths_normalized = observation[0]
        max_accumulated_waiting_time_per_lane_normalized = observation[2]
        
        max_accumulated_waiting_time_per_lane = np.array(self._get_max_accumulated_waiting_time_per_lane(), dtype=np.float32)
        
        R_linear = -0.25 * np.sum(queue_lengths_normalized) + -0.5*np.sum(max_accumulated_waiting_time_per_lane_normalized)
        R_progressive = -0.15* np.sum(np.maximum(0, max_accumulated_waiting_time_per_lane -120.0))

        reward = R_linear + R_progressive

        if changed_phase:
            reward += -5

        if rt:
            reward += -10
        
        if self.rt > 5 and phase_unchanged:
            reward += -15

        return reward
    
if __name__ == "__main__":
    env = TrafficEnvironment(route_file='SumoCfg/EWonly.rou.xml', delay=1000)
    env.reset()
    
    while True:  
        # action = env.action_space.sample()
        # os.system('cls')
        # action=np.random.randint(0, 4)
        action=0
        # for i in range(50):
        #     traci.simulationStep()
        observation, reward, done, info = env.step(action)
        done = traci.simulation.getMinExpectedNumber() == 0

        # traci.trafficlight.setPhase('C', 1)
        # os.system('cls')
        # print(info[0][0])
        # print(info[0][1])
        # print(info[0][2])
        # print(info[0][3])
        # print(info[0][4])
        print(info[1])
        # print(reward)
        print(env._get_max_accumulated_waiting_time_per_lane())
        print(env._get_queue_length())
        print(env._get_vehicle_count())
        print(env._get_sum_accumulated_waiting_time_per_lane())
        print(env._get_observation())
        print(reward)
        print(np.sum(env._get_observation()[2]), np.sum(env._get_observation()[0]))
        # print(env._calculate_reward(observation, changed_phase=False, rt=False, phase_unchanged=False))
        if done:
            break
        # os.system('cls')
    env.close()