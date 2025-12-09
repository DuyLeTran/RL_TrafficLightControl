import numpy as np
import traci
from collections import deque


# ============================================================================
# WAITING TIME MANAGER (Copy class này vào file của bạn)
# ============================================================================

class WaitingTimeManager:
    """
    Quản lý waiting time để loại bỏ pre-accumulated values
    """
    
    def __init__(self, observation_edges):
        """
        Args:
            observation_edges: List các edge groups như self.branches
        """
        self.observation_edges = set()
        for edge_group in observation_edges:
            for edge in edge_group.split():
                if "_" in edge:
                    edge_id = edge.rsplit("_", 1)[0]
                    self.observation_edges.add(edge_id)
                else:
                    self.observation_edges.add(edge)
        
        self.vehicle_baselines = {}  # {veh_id: baseline_waiting_time}
        self.vehicles_in_zone = set()
    
    def update(self):
        """Gọi MỖI STEP để update baselines"""
        current_vehicles = set()
        
        try:
            all_vehicles = traci.vehicle.getIDList()
            
            for veh_id in all_vehicles:
                try:
                    current_edge = traci.vehicle.getRoadID(veh_id)
                    
                    if current_edge in self.observation_edges:
                        current_vehicles.add(veh_id)
                        
                        # Xe MỚI vào
                        if veh_id not in self.vehicle_baselines:
                            waiting_time = traci.vehicle.getWaitingTime(veh_id)
                            self.vehicle_baselines[veh_id] = waiting_time
                except:
                    pass
            
            # Cleanup xe đã rời zone
            vehicles_left = self.vehicles_in_zone - current_vehicles
            for veh_id in vehicles_left:
                if veh_id in self.vehicle_baselines:
                    del self.vehicle_baselines[veh_id]
            
            self.vehicles_in_zone = current_vehicles
            
        except Exception as e:
            print(f"⚠️ Error in WaitingTimeManager: {e}")
    
    def get_adjusted_waiting_time(self, veh_id):
        """
        Lấy waiting time ĐÃ ĐIỀU CHỈNH (loại bỏ pre-accumulated)
        """
        try:
            current_waiting = traci.vehicle.getWaitingTime(veh_id)
            
            if veh_id in self.vehicle_baselines:
                baseline = self.vehicle_baselines[veh_id]
                adjusted = max(0.0, current_waiting - baseline)
                return adjusted
            else:
                return current_waiting
        except:
            return 0.0
    
    def reset(self):
        """Reset khi environment reset"""
        self.vehicle_baselines.clear()
        self.vehicles_in_zone.clear()