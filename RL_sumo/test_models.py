import os
import time
import sys
import traci  # <--- Cần import traci để lấy chỉ số
import argparse
from pathlib import Path
from collections import defaultdict

from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecFrameStack

# Import class môi trường của bạn
from utils.env import SumoEnv

# =============================
# 1. Class đo lường (TrafficMetrics)
# =============================
class TrafficMetrics:
    """Class dùng để tính toán chỉ số giao thông thực tế"""
    def __init__(self):
        self.total_waiting_time = 0.0
        self.vehicle_waiting_times = defaultdict(float)
        self.departed_vehicles = 0
        self.arrived_vehicles = 0
        self.vehicle_depart_times = {}
        
    def update(self):
        """Gọi hàm này sau mỗi step của env"""
        # Lấy danh sách xe hiện tại
        vehicle_ids = traci.vehicle.getIDList()
        
        step_waiting_time = 0.0
        for veh_id in vehicle_ids:
            # Lấy waiting time tích lũy của xe đó
            w_time = traci.vehicle.getWaitingTime(veh_id)
            self.vehicle_waiting_times[veh_id] = w_time
            step_waiting_time += w_time
            
            # Ghi nhận xe mới xuất phát
            if veh_id not in self.vehicle_depart_times:
                self.vehicle_depart_times[veh_id] = traci.simulation.getTime()
        
        self.total_waiting_time += step_waiting_time
        
        # Cập nhật số xe đã xuất phát và đã đến đích
        self.departed_vehicles = traci.simulation.getDepartedNumber()
        self.arrived_vehicles = traci.simulation.getArrivedNumber()
        
    def get_summary(self):
        """Trả về dictionary chứa các chỉ số"""
        sim_time = traci.simulation.getTime()
        vehicle_ids = traci.vehicle.getIDList()
        
        avg_waiting_time = 0.0
        if len(vehicle_ids) > 0:
            avg_waiting_time = sum(self.vehicle_waiting_times.values()) / len(self.vehicle_waiting_times)
        
        return {
            "time": sim_time,
            "total_wait": self.total_waiting_time,
            "avg_wait": avg_waiting_time,
            "active_veh": len(vehicle_ids),
            "arrived": self.arrived_vehicles
        }

# =============================
# 2. Cấu hình & Hàm hỗ trợ
# =============================
parser = argparse.ArgumentParser()
parser.add_argument("--algo", type=str, required=True, help="Model: PPO / A2C / DQN") 
parser.add_argument("--log_each_step", action="store_true", help="True để log reward")
parser.add_argument("--base_line_test", action="store_true", help="True chạy baseline")
parser.add_argument("--evaluate", action="store_true", help="True để log reward")
parser.add_argument("--gui", action="store_true", help="True để bật GUI SUMO khi train")
parser.add_argument("--route_dir", type=str, default = None, help="dir to route file of sumo environment.") 
args = parser.parse_args()

SUMOCFG_PATH = r".\utils\environments\edited_env\env.sumocfg"
TLS_ID = "J25"
LOG_DIR      = f"logs/{args.algo}/"
CALLBACKS_DIR = os.path.join(LOG_DIR, "callbacks/")

def newest_model(folder: Path):
    zips = list(folder.glob("*.zip"))
    if not zips: return None
    return max(zips, key=lambda f: f.stat().st_mtime)

def make_env():
    def _init():
        return SumoEnv(
            sumocfg_path=SUMOCFG_PATH,
            tls_id=TLS_ID,
            gui=args.gui,        # Bắt buộc True để xem
            port_seed=9999,
            is_test=True,     # Chế độ test
            log_each_step = args.log_each_step,
            base_line_test = args.base_line_test,
            is_evaluate=args.evaluate,
            algo_name=args.algo,
            route_dir = args.route_dir
        )
    return _init

# =============================
# 3. Hàm Test chính
# =============================
def test(model_name: str):
    model_name = model_name.upper()
    algo_map = {"PPO": PPO, "A2C": A2C, "DQN": DQN}

    if model_name not in algo_map:
        print(f"❌ Sai thuật toán: {model_name}")
        return

    algo_class = algo_map[model_name]
    log_dir = Path(LOG_DIR) / 'callbacks'

    # 1. Tìm model file
    if not log_dir.exists():
        print(f"❌ Không tìm thấy folder: {log_dir}")
        return
    
    model_path = newest_model(log_dir / "checkpoints")
    if not model_path and not args.base_line_test:
        print(f"❌ Không tìm thấy checkpoint nào trong {log_dir}")
        return

    
    if args.base_line_test: 
        print(f"\n✅ Running baseline")
    elif model_name:
        print(f"\n✅ Loading model: {model_name}")
        print(f"📂 File: {model_path.name}")

    # 2. Khởi tạo môi trường
    env = DummyVecEnv([make_env()])

    # 3. Xử lý VecNormalize (Quan trọng để model chạy đúng như lúc train)
    vecnormalize_dir = Path(CALLBACKS_DIR) / "vecnormalize_stats"
    last_vecnormalize = None
    
    # Tìm file stats mới nhất
    if vecnormalize_dir.exists():
        vec_files = list(vecnormalize_dir.glob(f"{args.algo}_sumo_vecnormalize_*.pkl"))
        if vec_files:
            last_vecnormalize = max(vec_files, key=lambda p: p.stat().st_mtime)

    if last_vecnormalize:
        print(f"✅ Loaded Stats: {last_vecnormalize.name}")
        env = VecNormalize.load(last_vecnormalize, env)
        env.training = False     # Tắt update stats
        env.norm_reward = False  # Không cần normalize reward khi test
    else:
        print("⚠️ Warning: Không tìm thấy VecNormalize stats. Model có thể chạy sai!")

    env = VecFrameStack(env, n_stack=3)

    # 4. Load Model
    model = algo_class.load(model_path, env=env)
    print("✅ Model loaded successfully!\n")

    # =============================
    # 5. VÒNG LẶP TEST + METRICS
    # =============================
    obs = env.reset()
    
    # Khởi tạo bộ đếm metrics
    metrics = TrafficMetrics()
    
    # print(f"{'='*60}")
    # print(f"{'Step':<10} | {'Phase':<10} | {'Waiting Time':<15} | {'Arrived':<10}")
    # print(f"{'='*60}")

    step = 0
    total_reward = 0

    while True:
        try:
            # AI dự đoán hành động
            action, _ = model.predict(obs, deterministic=True)
            
            # Thực thi hành động trong SUMO
            obs, reward, done, info = env.step(action)
            
            # --- CẬP NHẬT METRICS ---
            # Gọi trực tiếp traci để lấy số liệu thật
            #metrics.update()
            
            #total_reward += reward[0]
            #step += 1

            # In thông tin mỗi 10 bước (để đỡ spam console)
            #if step % 10 == 0:
                #m = metrics.get_summary()
                # Lấy phase hiện tại từ traci
                #current_phase = traci.trafficlight.getPhase(TLS_ID)
                
                #print(f"{step:<10} | {current_phase:<10} | {m['total_wait']:<15.1f} | {m['arrived']:<10}")

            # # Xử lý khi kết thúc Episode
            if done:
                obs = env.close()
                break



        except Exception as e:
            print(f"\n⚠️ Simulation stopped: {e}")
            break
        except KeyboardInterrupt:
            print("\n🛑 Stopped by user.")
            break

    env.close()
    print("Test complete.")

if __name__ == "__main__":
    test(args.algo)