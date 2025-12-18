# run_base.py
# ============================================
# Chạy SUMO với logic đèn BASE + logic xe đặc biệt
# Đo xem toàn bộ traffic chạy hết mất bao nhiêu giây
# ============================================

import os
import sys

import traci
from sumolib import checkBinary

# ĐƯỜNG DẪN TỚI FILE .sumocfg CỦA BẠN
SUMO_CFG = r"1.sumocfg"  # sửa lại cho đúng

# Có thể chọn "sumo-gui" để xem, hoặc "sumo" để chạy nhanh
USE_GUI = True

if USE_GUI:
    SUMO_BIN = checkBinary("sumo-gui")
else:
    SUMO_BIN = checkBinary("sumo")


def run_base():
    # Import logic xe đặc biệt
    import utils.vehicle_logic as vehicle_logic  # file vehicle_logic.py cùng folder

    # Lệnh start SUMO
    sumo_cmd = [
        SUMO_BIN,
        "-c", SUMO_CFG,
        "--start",              # cho sumo-gui tự chạy luôn
        "--quit-on-end",        # mô phỏng xong tự thoát
    ]

    traci.start(sumo_cmd)

    step = 0

    while True:
        # Nếu không còn xe trong mạng VÀ không còn xe chờ spawn
        if traci.simulation.getMinExpectedNumber() <= 0:
            break

        # Áp dụng logic xe đặc biệt (bỏ qua đèn, ưu tiên...)
        vehicle_logic.apply_special_bike_logic()

        # Bước mô phỏng
        traci.simulationStep()
        step += 1

    # Thời gian mô phỏng cuối cùng (giây)
    sim_time = traci.simulation.getTime()

    print("====================================")
    print(f"SỐ BƯỚC MÔ PHỎNG: {step}")
    print(f"TỔNG THỜI GIAN MÔ PHỎNG: {sim_time:.1f} s")
    print("=> Base của bạn với net + rou hiện tại")
    print("====================================")

    traci.close()


if __name__ == "__main__":
    run_base()
