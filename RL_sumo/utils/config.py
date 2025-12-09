# config.py
# ============================================
# CẤU HÌNH CHUNG CHO MÔI TRƯỜNG SUMO + TD3
# ============================================

# --------------------------------------------
# 1) Đường dẫn tới file cấu hình SUMO (.sumocfg)
#    -> File này sẽ load net.xml + rou.xml vào SUMO.
# --------------------------------------------
SUMO_CFG = r"./utils/environments/2_direction_intersection/1.sumocfg"


# --------------------------------------------
# 2) ID của traffic light trong file .net.xml
#    -> Nút giao chính cần điều khiển bằng RL.
# --------------------------------------------
TLS_ID = "J3"


# --------------------------------------------
# 3) Có mở SUMO-GUI hay không?
#    True  -> hiển thị mô phỏng (debug)
#    False -> chạy nhanh hơn, dùng khi train thật
# --------------------------------------------
USE_GUI = True # Khi train RL nên để False, khi test để True


# --------------------------------------------
# 4) Độ dài mỗi bước mô phỏng trong SUMO (giây)
#    Ví dụ:
#       0.1 -> mỗi simulationStep = 0.1s (mượt nhưng chậm hơn)
#       1.0 -> mỗi simulationStep = 1s  (nhanh hơn)
# --------------------------------------------
STEP_LENGTH = 1


# --------------------------------------------
# 5) Số bước tối đa của mỗi episode
#    None  -> Episode chỉ kết thúc khi hết xe
#    3600  -> Cắt episode sau 3600 bước RL
# --------------------------------------------
MAX_EPISODE_STEPS = None
