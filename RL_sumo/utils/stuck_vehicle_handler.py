"""
Module xử lý xe bị kẹt trong SUMO simulation
Phát hiện và giải quyết tình trạng deadlock/gridlock không do đèn đỏ
"""

import traci
import math
from typing import List, Dict, Optional


class StuckVehicleHandler:
    """
    Class quản lý phát hiện và xử lý xe bị kẹt
    """
    
    def __init__(self, stuck_threshold=3.0, check_interval=10.0, step_length = 5):
        """
        Args:
            stuck_threshold: Thời gian chờ (giây) để coi là bị kẹt
            check_interval: Khoảng thời gian giữa các lần kiểm tra (giây)
        """
        self.stuck_threshold = stuck_threshold
        self.check_interval = check_interval
        self.step_length = step_length
        self.last_check_time = 0.0
        
        # Statistics
        self.total_reroutes = 0
        self.total_teleports = 0
        self.total_removals = 0
        self.stuck_vehicle_history = []
        """Thêm vào __init__ của class"""

        # ... các biến khác ...
        self.vehicle_green_waiting = {}  # {veh_id: accumulated_waiting_at_green}
        self.vehicle_last_speed = {}     # {veh_id: last_speed}
        self.green_lanes_cache = set()   # Cache lanes đang xanh
        self.last_tls_states = {}        # Track state changes
    
    def should_check(self, current_time: float) -> bool:
        """
        Kiểm tra xem có nên check xe bị kẹt không (dựa vào interval)
        
        Note: Nếu check_interval = 0, sẽ check mỗi step (real-time)
        """
        if self.check_interval == 0:
            return True  # Check mỗi step
        
        if current_time - self.last_check_time >= self.check_interval:
            self.last_check_time = current_time
            return True
        return False

    


    def get_current_green_lanes(self) -> set:
        """
        Lấy danh sách lane đang XANH (phase hiện tại)
        
        Returns:
            Set các lane_id đang có đèn xanh
        """
        green_lanes = set()
        
        try:
            tls_ids = traci.trafficlight.getIDList()
            
            for tls_id in tls_ids:
                current_state = traci.trafficlight.getRedYellowGreenState(tls_id)
                controlled_lanes = traci.trafficlight.getControlledLanes(tls_id)
                
                for i, state_char in enumerate(current_state):
                    if i < len(controlled_lanes) and state_char.lower() == 'g':
                        green_lanes.add(controlled_lanes[i])
            
        except Exception as e:
            print(f"Error getting green lanes: {e}")
        
        return green_lanes


    def update_green_waiting_time(self):
        """
        Cập nhật waiting time CHỈ khi đèn XANH mỗi step
        Gọi hàm này trong simulation loop mỗi step
        """
        try:
            # Lấy lanes đang xanh
            self.green_lanes_cache = self.get_current_green_lanes()
            
            all_vehicle_ids = traci.vehicle.getIDList()
            
            for veh_id in all_vehicle_ids:
                try:
                    lane_id = traci.vehicle.getLaneID(veh_id)
                    speed = traci.vehicle.getSpeed(veh_id)
                    
                    # Khởi tạo nếu xe mới
                    if veh_id not in self.vehicle_green_waiting:
                        self.vehicle_green_waiting[veh_id] = 0.0
                        self.vehicle_last_speed[veh_id] = speed
                    
                    # ==========================================
                    # CHỈ tích lũy waiting time khi:
                    # 1. Đang ở lane XANH
                    # 2. Tốc độ gần 0
                    # ==========================================
                    if lane_id in self.green_lanes_cache and speed < 0.1:
                        # Tích lũy thêm 1 step (1s nếu step-length = 1)
                        self.vehicle_green_waiting[veh_id] += self.step_length
                    
                    # Reset nếu xe đã di chuyển
                    elif speed > 0.5:
                        self.vehicle_green_waiting[veh_id] = 0.0
                    
                    self.vehicle_last_speed[veh_id] = speed
                    
                except Exception as e:
                    pass
            
            # Dọn dẹp xe đã rời khỏi simulation
            current_ids = set(all_vehicle_ids)
            self.vehicle_green_waiting = {k: v for k, v in self.vehicle_green_waiting.items() if k in current_ids}
            self.vehicle_last_speed = {k: v for k, v in self.vehicle_last_speed.items() if k in current_ids}
            
        except Exception as e:
            print(f"Error updating green waiting time: {e}")


    def detect_stuck_vehicles(self) -> List[Dict]:
        """
        Phát hiện xe bị kẹt dựa trên WAITING TIME Ở ĐÈN XANH
        
        Logic:
        - Tổng waiting time = A (bao gồm cả đèn đỏ)
        - Waiting time ở xanh = B (chỉ khi đèn xanh mà không di chuyển)
        - Waiting time ở đỏ = A - B
        - Nếu B > threshold → XE BỊ KẸT
        
        Returns:
            List các vehicle info bị kẹt
        """
        stuck_vehicles = []
        
        try:
            all_vehicle_ids = traci.vehicle.getIDList()
            
            for veh_id in all_vehicle_ids:
                try:
                    # Lấy tổng waiting time (bao gồm đèn đỏ + xanh)
                    total_waiting = traci.vehicle.getWaitingTime(veh_id)
                    
                    # Lấy waiting time CHỈ ở đèn xanh (tự tracking)
                    green_waiting = self.vehicle_green_waiting.get(veh_id, 0.0)
                    
                    # Ước tính waiting time ở đèn đỏ
                    red_waiting = max(0, total_waiting - green_waiting)
                    
                    # ==========================================
                    # LOGIC PHÁT HIỆN KẸT:
                    # Nếu xe chờ lâu Ở ĐÈN XANH → KẸT
                    # ==========================================
                    if green_waiting > self.stuck_threshold:
                        lane_id = traci.vehicle.getLaneID(veh_id)
                        speed = traci.vehicle.getSpeed(veh_id)
                        accel = traci.vehicle.getAcceleration(veh_id)
                        
                        # Đảm bảo xe thực sự không di chuyển
                        if speed < 0.1 and accel <= 0:
                            route = traci.vehicle.getRoute(veh_id)
                            target_edge = route[-1]
                            remaining_distance = traci.vehicle.getDrivingDistance(veh_id, target_edge, 0)
                            
                            stuck_info = {
                                'id': veh_id,
                                'total_waiting': total_waiting,      # Tổng (đỏ + xanh)
                                'green_waiting': green_waiting,      # CHỈ ở xanh
                                'red_waiting': red_waiting,          # Ước tính đỏ
                                'speed': speed,
                                'acceleration': accel,
                                'lane': lane_id,
                                'position': traci.vehicle.getPosition(veh_id),
                                'edge': traci.vehicle.getRoadID(veh_id),
                                'routeRemainder': remaining_distance
                            }
                            stuck_vehicles.append(stuck_info)
                
                except Exception as e:
                    pass
            
            # Sắp xếp theo green_waiting (xe kẹt lâu nhất lên trước)
            stuck_vehicles.sort(key=lambda x: x['green_waiting'], reverse=True)

            # Lưu vào history
            if stuck_vehicles:
                self.stuck_vehicle_history.append({
                    'time': traci.simulation.getTime(),
                    'count': len(stuck_vehicles),
                    'vehicles': [v['id'] for v in stuck_vehicles]
                })
            
            return stuck_vehicles

        except Exception as e:
            print(f"Error detecting stuck vehicles: {e}")
            return []
    
    def handle_stuck_vehicle_reroute(self, veh_id: str) -> bool:
        """
        Tính toán route mới cho xe bị kẹt
        
        Args:
            veh_id: ID của xe
            
        Returns:
            True nếu reroute thành công
        """
        try:
            # Lấy đích đến hiện tại
            current_route = traci.vehicle.getRoute(veh_id)
            if len(current_route) < 2:
                return False
            
            destination = current_route[-1]  # Edge cuối cùng
            
            # Tính route mới tránh edge hiện tại
            current_edge = traci.vehicle.getRoadID(veh_id)
            
            # Dùng SUMO tính route mới
            new_route = traci.simulation.findRoute(current_edge, destination)
            
            if new_route and len(new_route.edges) > 1:
                # Set route mới
                traci.vehicle.setRoute(veh_id, new_route.edges)
                
                # ===== MỚI: FORCE XE DI CHUYỂN =====
                # Reset waiting time về 0
                traci.vehicle.setSpeed(veh_id, -1)  # -1 = trả lại tốc độ tự động
                
                # Set acceleration để xe bắt đầu tăng tốc
                try:
                    traci.vehicle.setAcceleration(veh_id, 2.6, 1.0)  # Tăng tốc mạnh trong 1s
                except:
                    pass  # Nếu không hỗ trợ setAcceleration, bỏ qua
                
                print(f"🔄 Reroute xe {veh_id}: {len(new_route.edges)} edges")
                self.total_reroutes += 1
                return True
            else:
                print(f"⚠️ Không tìm được route mới cho {veh_id}")
                return False
                
        except Exception as e:
            print(f"❌ Lỗi reroute xe {veh_id}: {e}")
            return False
    
    def handle_stuck_vehicle_teleport(self, veh_id: str, teleport_distance: float = 100.0) -> bool:
        """
        Teleport xe ra khỏi vị trí kẹt
        
        Args:
            veh_id: ID của xe
            teleport_distance: Khoảng cách teleport (meters)
            
        Returns:
            True nếu teleport thành công
        """
        try:
            # Phương pháp 1: moveTo (ưu tiên)
            current_edge = traci.vehicle.getRoadID(veh_id)
            current_lane_index = traci.vehicle.getLaneIndex(veh_id)
            current_pos = traci.vehicle.getLanePosition(veh_id)
            
            # Tính vị trí mới (tiến xa hơn)
            lane_id = f"{current_edge}_{current_lane_index}"
            lane_length = traci.lane.getLength(lane_id)
            new_pos = min(current_pos + teleport_distance, lane_length - 1)
            
            # Teleport
            traci.vehicle.moveTo(veh_id, lane_id, new_pos)
            
            print(f"📍 Teleport xe {veh_id} từ {current_pos:.1f}m → {new_pos:.1f}m")
            self.total_teleports += 1
            return True
            
        except Exception as e:
            print(f"⚠️ moveTo thất bại cho xe {veh_id}: {e}")
            
            # Phương pháp 2: moveToXY (fallback)
            try:
                pos = traci.vehicle.getPosition(veh_id)
                angle = traci.vehicle.getAngle(veh_id)
                
                # Di chuyển về phía trước theo hướng hiện tại
                angle_rad = math.radians(angle)
                new_x = pos[0] + teleport_distance * math.sin(angle_rad)
                new_y = pos[1] + teleport_distance * math.cos(angle_rad)
                
                traci.vehicle.moveToXY(
                    vehID=veh_id,
                    edgeID="",
                    laneIndex=-1,
                    x=new_x,
                    y=new_y,
                    angle=traci.constants.INVALID_DOUBLE_VALUE,
                    keepRoute=1
                )
                
                print(f"📍 Teleport xe {veh_id} bằng moveToXY")
                self.total_teleports += 1
                return True
                
            except Exception as e2:
                print(f"❌ Cả 2 phương pháp teleport đều thất bại cho {veh_id}: {e2}")
                return False
    
    def handle_stuck_vehicle_remove(self, veh_id: str) -> bool:
        """
        Xóa xe bị kẹt khỏi simulation
        
        Args:
            veh_id: ID của xe
            
        Returns:
            True nếu xóa thành công
        """
        try:
            # Xóa xe
            traci.vehicle.remove(veh_id, reason=traci.constants.REMOVE_VAPORIZED)
            print(f"🗑️ Xóa xe bị kẹt: {veh_id}")
            self.total_removals += 1
            return True
            
        except Exception as e:
            print(f"❌ Lỗi xóa xe {veh_id}: {e}")
            return False
    
    def handle_all_stuck_vehicles(self, strategy: str = "cascade") -> Dict:
        """
        Xử lý tất cả xe bị kẹt theo chiến lược
        
        Args:
            strategy: 
                - "cascade": Thử reroute -> teleport -> remove
                - "reroute_only": Chỉ reroute
                - "teleport_only": Chỉ teleport
                - "remove_only": Chỉ xóa
        
        Returns:
            Dict chứa thống kê xử lý
        """
        stuck_vehicles = self.detect_stuck_vehicles()
        
        if not stuck_vehicles:
            return {
                'found': 0,
                'rerouted': 0,
                'teleported': 0,
                'removed': 0
            }
        
        print(f"\n⚠️ Phát hiện {len(stuck_vehicles)} xe bị kẹt")
        
        rerouted = 0
        teleported = 0
        removed = 0
        
        for stuck_info in stuck_vehicles[:1]:
            veh_id = stuck_info['id']
            
            if strategy == "cascade":
                # Thử reroute trước
                if self.handle_stuck_vehicle_reroute(veh_id):
                    rerouted += 1
                    continue
                
                # Nếu reroute thất bại, thử teleport
                if self.handle_stuck_vehicle_teleport(veh_id):
                    teleported += 1
                    continue
                
                # Cuối cùng, xóa xe
                if self.handle_stuck_vehicle_remove(veh_id):
                    removed += 1
            
            elif strategy == "reroute_only":
                if self.handle_stuck_vehicle_reroute(veh_id):
                    rerouted += 1
            
            elif strategy == "teleport_only":
                if self.handle_stuck_vehicle_teleport(veh_id):
                    teleported += 1
            
            elif strategy == "remove_only":
                if self.handle_stuck_vehicle_remove(veh_id):
                    removed += 1
        
        result = {
            'found': len(stuck_vehicles),
            'rerouted': rerouted,
            'teleported': teleported,
            'removed': removed
        }
        
        print(f"✅ Xử lý: {rerouted} rerouted, {teleported} teleported, {removed} removed\n")
        
        return result
    
    def get_statistics(self) -> Dict:
        """
        Lấy thống kê tổng thể
        """
        return {
            'total_reroutes': self.total_reroutes,
            'total_teleports': self.total_teleports,
            'total_removals': self.total_removals,
            'total_handled': self.total_reroutes + self.total_teleports + self.total_removals,
            'history_length': len(self.stuck_vehicle_history)
        }
    
    def reset_statistics(self):
        """
        Reset thống kê
        """
        self.total_reroutes = 0
        self.total_teleports = 0
        self.total_removals = 0
        self.stuck_vehicle_history = []


# ============================================================================
# STANDALONE FUNCTIONS (backward compatibility)
# ============================================================================

def detect_stuck_vehicles(stuck_threshold=30.0) -> List[Dict]:
    """
    Wrapper function để giữ backward compatibility
    """
    handler = StuckVehicleHandler(stuck_threshold=stuck_threshold)
    return handler.detect_stuck_vehicles()


def handle_stuck_vehicle_reroute(veh_id: str) -> bool:
    """
    Wrapper function để giữ backward compatibility
    """
    handler = StuckVehicleHandler()
    return handler.handle_stuck_vehicle_reroute(veh_id)


def handle_stuck_vehicle_teleport(veh_id: str, teleport_distance: float = 50.0) -> bool:
    """
    Wrapper function để giữ backward compatibility
    """
    handler = StuckVehicleHandler()
    return handler.handle_stuck_vehicle_teleport(veh_id, teleport_distance)


def handle_stuck_vehicle_remove(veh_id: str) -> bool:
    """
    Wrapper function để giữ backward compatibility
    """
    handler = StuckVehicleHandler()
    return handler.handle_stuck_vehicle_remove(veh_id)