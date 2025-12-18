import random 

def _generate_random_scenarios(num_scenarios=10):
    """
    Tự động tạo scenarios mới với tỷ lệ random
    
    Args:
        num_scenarios: Số lượng scenarios tạo ra
    
    Returns:
        List các scenario dict
    """
    scenarios = []
    
    # Các route types có sẵn (dựa trên file rou của bạn)
    flow_configs = [
        {"id": "left_cars", "type": "car_vType", "route": "main_left_routes_only"},
        {"id": "left_motorbike", "type": "motorbike_vType", "route": "main_left_routes_only"},
        {"id": "right_car", "type": "car_vType", "route": "main_right_only"},
        {"id": "right_motorbike", "type": "motorbike_vType", "route": "main_right_only"},
        {"id": "straight_cars_0", "type": "car_vType", "route": "main_straight_only"},
        {"id": "straight_motorbike_0", "type": "motorbike_vType", "route": "main_straight_only"},
        {"id": "straight_cars_1", "type": "car_vType", "route": "main_straight_only"},
        {"id": "straight_motorbike_1", "type": "motorbike_vType", "route": "main_straight_only"},
        {"id": "side_cars", "type": "car_vType", "route": "side_routes_only"},
        {"id": "side_motorbike", "type": "motorbike_vType", "route": "side_routes_only"},
        {"id": "all_bus_1", "type": "bus_vType", "route": "large_scale_vehicle_routes"},
        {"id": "all_truck_1", "type": "truck_vType", "route": "large_scale_vehicle_routes"},
    ]
    
    for i in range(num_scenarios):
        # Random flow rates cho mỗi loại xe
        flows = []
        for config in flow_configs:
            # Random period từ exp(0.3) đến exp(2.5)
            # exp(0.3) = nhiều xe, exp(2.5) = ít xe
            period_param = round(random.uniform(0.3, 2.5), 2)
            
            flows.append({
                "id": config["id"],
                "type": config["type"],
                "route": config["route"],
                "begin": "0.00",
                "end": "2500.00",
                "period": f"exp({period_param})",
                "departLane": _get_depart_lane(config["id"])
            })
        
        # Tính flow_multiplier (tổng traffic density)
        # exp(x) nhỏ = nhiều xe, exp(x) lớn = ít xe
        # => flow_multiplier = tổng (1/x)
        total_density = sum(1.0 / float(f["period"].split("(")[1].split(")")[0]) for f in flows)
        flow_multiplier = round(total_density, 2)
        
        scenario = {
            "name": f"auto_gen_{i+1}",
            "flows": flows,
            "flow_multiplier": flow_multiplier,
            "description": f"Auto-generated scenario {i+1} (density: {flow_multiplier:.2f})"
        }
        
        scenarios.append(scenario)
    
    # Sort theo độ khó (flow_multiplier)
    scenarios.sort(key=lambda x: x["flow_multiplier"])
    
    print(f"  ✨ Generated {num_scenarios} scenarios with density range: "
          f"{scenarios[0]['flow_multiplier']:.2f} - {scenarios[-1]['flow_multiplier']:.2f}")
    
    return scenarios


def _get_depart_lane(flow_id):
    """
    Lấy departLane phù hợp cho mỗi flow
    """
    lane_config = {
        "left_cars": "2",
        "left_motorbike": "2",
        "right_car": "0",
        "right_motorbike": "0",
        "straight_cars_0": "0",
        "straight_motorbike_0": "0",
        "straight_cars_1": "1",
        "straight_motorbike_1": "1",
        "side_cars": "random",
        "side_motorbike": "random",
        "all_bus_1": "1",
        "all_truck_1": "1"
    }
    return lane_config.get(flow_id, "random")