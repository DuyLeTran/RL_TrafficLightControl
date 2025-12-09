"""
SUMO Vehicle Type and Route Generator
Tạo file additional.xml với car, motorbike, bus, truck
"""

import xml.etree.ElementTree as ET
from xml.dom import minidom


class SumoVehicleGenerator:
    """Class để generate SUMO vehicle types và routes"""
    
    def __init__(self):
        self.root = ET.Element('additional')
        self.root.set('xmlns:xsi', 'http://www.w3.org/2001/XMLSchema-instance')
        self.root.set('xsi:noNamespaceSchemaLocation', 'http://sumo.dlr.de/xsd/additional_file.xsd')
    
    def add_comment(self, parent, text):
        """Thêm comment vào XML"""
        comment = ET.Comment(text)
        parent.append(comment)
    
    def create_vehicle_type(self, vtype_id, vclass, color, params):
        """Tạo một vehicle type với các tham số"""
        vtype = ET.Element('vType')
        vtype.set('id', vtype_id)
        vtype.set('vClass', vclass)
        vtype.set('color', color)
        
        # Set tất cả các tham số
        for key, value in params.items():
            vtype.set(key, str(value))
        
        return vtype
    
    def create_car_types(self):
        """Tạo car vehicle types"""
        car_dist = ET.SubElement(self.root, 'vTypeDistribution')
        car_dist.set('id', 'car_vType')
        
        self.add_comment(car_dist, """
        CAR VEHICLE TYPES - Tối ưu để tránh kẹt xe:
        - maxSpeedLat: 8.0 - Di chuyển ngang cực nhanh
        - minGapLat: 0.01 - Chấp nhận gần như chạm nhau
        - lcSublane: 8.0 - Cực kỳ linh hoạt trong lane
        - collisionMinGapFactor: 0.01 - Cho phép "xô" nhẹ để thoát khỏi kẹt
        """)
        
        # Tham số chung cho car
        car_base_params = {
            'width': 1.6,
            'length': 4.0,
            'minGap': 0.5,
            'maxSpeed': 17,
            'accel': 4.5,
            'decel': 6.0,
            'emergencyDecel': 10.0,
            'speedFactor': 1.3,
            'speedDev': 0.3,
            'latAlignment': 'arbitrary',
            'maxSpeedLat': 8.0,
            'minGapLat': 0.01,
            'lcSublane': 8.0,
            'lcPushy': 1.0,
            'lcPushyGap': 0.1,
            'lcAssertive': 20,
            'lcKeepRight': 0,
            'lcSpeedGain': 3.0,
            'lcStrategic': 3.0,
            'lcCooperative': 0.2,
            'jmIgnoreJunctionFoeProb': 0.9,
            'jmDriveAfterRedTime': 5.0,
            'jmDriveAfterYellowTime': 6.0,
            'jmIgnoreKeepClearTime': 0.1,
            'jmTimegapMinor': 0.2,
            'jmCrossingGap': 0.5,
            'jmIgnoreFoeProb': 0.8,
            'jmIgnoreFoeSpeed': 20.0,
            'jmStoplineGap': 0.05,
            'jmDriveRedSpeed': 17.0,
            'jmSigmaMinor': 1.0,
            'impatience': 1.0,
            'carFollowModel': 'IDM',
            'tau': 0.3,
            'sigma': 1.0,
            'collisionMinGapFactor': 0.01
        }
        
        # Các màu xe và xác suất
        car_colors = [
            ('car_red_slow', '255,0,0', 0.1),
            ('car_blue_slow', '0,0,255', 0.1),
            ('car_green_slow', '0,255,0', 0.1),
            ('car_yellow_slow', '255,255,0', 0.6),  # Màu vàng chiếm nhiều nhất
            ('car_purple_slow', '128,0,255', 0.1)
        ]
        
        for car_id, color, prob in car_colors:
            params = car_base_params.copy()
            params['probability'] = prob
            vtype = self.create_vehicle_type(car_id, 'passenger', color, params)
            car_dist.append(vtype)
    
    def create_motorbike_types(self):
        """Tạo motorbike vehicle types"""
        bike_dist = ET.SubElement(self.root, 'vTypeDistribution')
        bike_dist.set('id', 'motorbike_vType')
        
        self.add_comment(bike_dist, """
        MOTORBIKE VEHICLE TYPES - Cực kỳ linh hoạt:
        - width: 0.6 - Nhỏ gọn, dễ lách
        - maxSpeedLat: 10.0 - Di chuyển ngang rất nhanh
        - lcAssertive: 25 - Cực kỳ quyết đoán
        """)
        
        # Tham số cho motorbike
        bike_base_params = {
            'width': 0.6,
            'length': 2.0,
            'maxSpeed': 17,
            'accel': 4.0,
            'decel': 7.0,
            'emergencyDecel': 10.0,
            'speedFactor': 1.3,
            'speedDev': 0.3,
            'latAlignment': 'arbitrary',
            'maxSpeedLat': 10.0,
            'minGapLat': 0.01,
            'lcSublane': 10.0,
            'lcPushy': 1.0,
            'lcPushyGap': 0.05,
            'lcAssertive': 25,
            'lcKeepRight': 0,
            'lcSpeedGain': 3.5,
            'lcStrategic': 2.0,
            'lcCooperative': 0.2,
            'jmIgnoreJunctionFoeProb': 0.9,
            'jmDriveAfterRedTime': 5.0,
            'jmDriveAfterYellowTime': 6.0,
            'jmIgnoreKeepClearTime': 0.2,
            'jmTimegapMinor': 0.2,
            'jmCrossingGap': 0.3,
            'jmIgnoreFoeProb': 0.8,
            'jmIgnoreFoeSpeed': 20.0,
            'jmStoplineGap': 0.03,
            'jmDriveRedSpeed': 17.0,
            'jmSigmaMinor': 1.0,
            'impatience': 1.0,
            'carFollowModel': 'IDM',
            'tau': 0.3,
            'sigma': 1.0,
            'collisionMinGapFactor': 0.01
        }
        
        bike_colors = [
            ('red_slow', '255,0,0', 0.1),
            ('blue_slow', '0,0,255', 0.1),
            ('green_slow', '0,255,0', 0.1),
            ('yellow_slow', '255,255,0', 0.6),
            ('purple_slow', '128,0,255', 0.1)
        ]
        
        for bike_id, color, prob in bike_colors:
            params = bike_base_params.copy()
            params['probability'] = prob
            vtype = self.create_vehicle_type(bike_id, 'motorcycle', color, params)
            bike_dist.append(vtype)
    
    def create_bus_types(self):
        """Tạo bus vehicle types"""
        bus_dist = ET.SubElement(self.root, 'vTypeDistribution')
        bus_dist.set('id', 'bus_vType')
        
        self.add_comment(bus_dist, """
        BUS VEHICLE TYPES - Xe lớn nhưng vẫn linh hoạt:
        - width: 2.5 - Xe bus rộng hơn
        - length: 12.0 - Xe dài
        - maxSpeedLat: 3.0 - Di chuyển ngang chậm hơn (xe lớn)
        """)
        
        bus_base_params = {
            'width': 2.5,
            'length': 12.0,
            'minGap': 1.0,
            'maxSpeed': 14,
            'accel': 2.5,
            'decel': 4.5,
            'emergencyDecel': 7.0,
            'speedFactor': 1.0,
            'speedDev': 0.1,
            'latAlignment': 'arbitrary',
            'maxSpeedLat': 3.0,
            'minGapLat': 0.2,
            'lcSublane': 3.0,
            'lcPushy': 0.8,
            'lcPushyGap': 0.3,
            'lcAssertive': 10,
            'lcKeepRight': 0,
            'lcSpeedGain': 1.5,
            'lcStrategic': 1.5,
            'lcCooperative': 0.5,
            'jmIgnoreJunctionFoeProb': 0.6,
            'jmDriveAfterRedTime': 2.0,
            'jmDriveAfterYellowTime': 3.0,
            'jmIgnoreKeepClearTime': 0.5,
            'jmTimegapMinor': 0.5,
            'jmCrossingGap': 2.0,
            'jmIgnoreFoeProb': 0.5,
            'jmIgnoreFoeSpeed': 15.0,
            'jmStoplineGap': 0.5,
            'jmDriveRedSpeed': 12.0,
            'jmSigmaMinor': 0.8,
            'impatience': 0.7,
            'carFollowModel': 'IDM',
            'tau': 0.8,
            'sigma': 0.5,
            'collisionMinGapFactor': 0.1
        }
        
        bus_colors = [
            ('bus_red', '200,0,0', 0.2),
            ('bus_blue', '0,100,200', 0.3),
            ('bus_green', '0,150,0', 0.3),
            ('bus_orange', '255,140,0', 0.2)
        ]
        
        for bus_id, color, prob in bus_colors:
            params = bus_base_params.copy()
            params['probability'] = prob
            vtype = self.create_vehicle_type(bus_id, 'bus', color, params)
            bus_dist.append(vtype)
    
    def create_truck_types(self):
        """Tạo truck vehicle types"""
        truck_dist = ET.SubElement(self.root, 'vTypeDistribution')
        truck_dist.set('id', 'truck_vType')
        
        self.add_comment(truck_dist, """
        TRUCK VEHICLE TYPES - Xe tải lớn, chạy chậm:
        - width: 2.5 - Rộng
        - length: 8.0 - Dài
        - maxSpeed: 12 - Chạy chậm hơn
        """)
        
        truck_base_params = {
            'width': 2.5,
            'length': 8.0,
            'minGap': 1.5,
            'maxSpeed': 12,
            'accel': 2.0,
            'decel': 4.0,
            'emergencyDecel': 6.0,
            'speedFactor': 0.9,
            'speedDev': 0.1,
            'latAlignment': 'arbitrary',
            'maxSpeedLat': 2.5,
            'minGapLat': 0.3,
            'lcSublane': 2.5,
            'lcPushy': 0.6,
            'lcPushyGap': 0.5,
            'lcAssertive': 8,
            'lcKeepRight': 1,
            'lcSpeedGain': 1.0,
            'lcStrategic': 1.0,
            'lcCooperative': 0.7,
            'jmIgnoreJunctionFoeProb': 0.4,
            'jmDriveAfterRedTime': 1.0,
            'jmDriveAfterYellowTime': 2.0,
            'jmIgnoreKeepClearTime': 1.0,
            'jmTimegapMinor': 0.8,
            'jmCrossingGap': 3.0,
            'jmIgnoreFoeProb': 0.3,
            'jmIgnoreFoeSpeed': 10.0,
            'jmStoplineGap': 1.0,
            'jmDriveRedSpeed': 8.0,
            'jmSigmaMinor': 0.5,
            'impatience': 0.5,
            'carFollowModel': 'IDM',
            'tau': 1.0,
            'sigma': 0.3,
            'collisionMinGapFactor': 0.2
        }
        
        truck_colors = [
            ('truck_gray', '128,128,128', 0.3),
            ('truck_white', '230,230,230', 0.3),
            ('truck_brown', '139,90,43', 0.2),
            ('truck_darkblue', '0,0,139', 0.2)
        ]
        
        for truck_id, color, prob in truck_colors:
            params = truck_base_params.copy()
            params['probability'] = prob
            vtype = self.create_vehicle_type(truck_id, 'truck', color, params)
            truck_dist.append(vtype)
    
    def create_routes(self, route_id_prefix, edges_list):
        """Tạo route distribution"""
        route_dist = ET.SubElement(self.root, 'routeDistribution')
        route_dist.set('id', route_id_prefix)
        
        for i, (edges, prob) in enumerate(edges_list, 1):
            route = ET.SubElement(route_dist, 'route')
            route.set('id', f'{route_id_prefix}_r{i}')
            route.set('edges', edges)
            route.set('probability', str(prob))
    
    def create_car_routes(self):
        """Tạo car routes"""
        self.add_comment(self.root, ' CAR ROUTES ')
        
        car_routes = [
            ('-E4 -E1 E5 E6', 0.1),
            ('-E4 -E1 E3', 0.1),
            ('-E4 -E1 E2', 0.01),
            ('-E2 E3', 0.05),
            ('-E2 E1 E4', 0.05),
            ('-E2 E5 E6', 0.05),
            ('E7 E8 E1 E4', 0.1),
            ('E7 E8 E2', 0.1),
            ('E7 E8 E3', 0.05),
            ('-E3 E5 E6', 0.05),
            ('-E3 E1 E4', 0.05),
            ('-E3 E2', 0.01)
        ]
        
        self.create_routes('car_routes', car_routes)
    
    def create_motorbike_routes(self):
        """Tạo motorbike routes"""
        self.add_comment(self.root, ' MOTORBIKE ROUTES ')
        
        bike_routes = [
            ('-E4 -E1 E5 E6', 0.1),
            ('-E4 -E1 E3', 0.1),
            ('-E4 -E1 E2', 0.05),
            ('-E2 E3', 0.05),
            ('-E2 E1 E4', 0.05),
            ('-E2 E5 E6', 0.1),
            ('E7 E8 E1 E4', 0.1),
            ('E7 E8 E2', 0.1),
            ('E7 E8 E3', 0.05),
            ('-E3 E5 E6', 0.05),
            ('-E3 E1 E4', 0.05),
            ('-E3 E2', 0.05)
        ]
        
        self.create_routes('motorbike_routes', bike_routes)
    
    def create_bus_routes(self):
        """Tạo bus routes - Chủ yếu đi thẳng"""
        self.add_comment(self.root, ' BUS ROUTES - Tuyến xe buýt cố định ')
        
        bus_routes = [
            ('-E4 -E1 E5 E6', 0.3),  # Tuyến chính
            ('E7 E8 E1 E4', 0.3),    # Tuyến chính
            ('-E2 E1 E4', 0.2),
            ('-E3 E5 E6', 0.2)
        ]
        
        self.create_routes('bus_routes', bus_routes)
    
    def create_truck_routes(self):
        """Tạo truck routes - Tránh đường đông"""
        self.add_comment(self.root, ' TRUCK ROUTES - Ưu tiên đường ít xe ')
        
        truck_routes = [
            ('-E4 -E1 E5 E6', 0.2),
            ('E7 E8 E1 E4', 0.2),
            ('-E2 E5 E6', 0.2),
            ('-E3 E1 E4', 0.2),
            ('-E2 E3', 0.1),
            ('-E3 E2', 0.1)
        ]
        
        self.create_routes('truck_routes', truck_routes)
    
    def generate(self, output_file='types.add.xml'):
        """Generate file XML"""
        # Tạo vehicle types
        self.create_car_types()
        self.create_motorbike_types()
        self.create_bus_types()
        self.create_truck_types()
        
        # Tạo routes
        self.create_car_routes()
        self.create_motorbike_routes()
        self.create_bus_routes()
        self.create_truck_routes()
        
        # Chuyển sang string và format đẹp
        xml_str = ET.tostring(self.root, encoding='utf-8')
        dom = minidom.parseString(xml_str)
        pretty_xml = dom.toprettyxml(indent='    ', encoding='UTF-8')
        
        # Ghi file
        with open(output_file, 'wb') as f:
            f.write(pretty_xml)
        
        print(f"✅ Đã tạo file: {output_file}")
        print(f"📊 Thống kê:")
        print(f"   - Car types: 5")
        print(f"   - Motorbike types: 5")
        print(f"   - Bus types: 4")
        print(f"   - Truck types: 4")
        print(f"   - Car routes: 12")
        print(f"   - Motorbike routes: 12")
        print(f"   - Bus routes: 4")
        print(f"   - Truck routes: 6")


def main():
    """Hàm main"""
    print("🚗 SUMO Vehicle Type & Route Generator")
    print("="*50)
    
    generator = SumoVehicleGenerator()
    generator.generate('types.add.xml')
    
    print("\n💡 Tips:")
    print("   1. Thêm vào .sumocfg:")
    print("      <processing>")
    print("          <lateral-resolution value=\"0.05\"/>")
    print("          <collision.action value=\"teleport\"/>")
    print("      </processing>")
    print("   2. Load file này trong SUMO config:")
    print("      <additional-files value=\"types.add.xml\"/>")


if __name__ == "__main__":
    main()