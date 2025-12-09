# =============================================================
# vehicle_logic.py — BẢN SỬA FULL, CHUẨN KHÔNG BUG
# =============================================================
import traci

# Nhóm xe đặc biệt
SPECIAL_TYPES = {"moto_straight", "moto_rightA", "moto_rightB"}

# SpeedMode CHUẨN cho xe đặc biệt:
# ---------------------------------------------------------------
# bit0 = safety speed
# bit1 = accel
# bit2 = decel
# bit3 = right-of-way
# bit4 = TLS
#
# Ta muốn: 0b00010111 = 23
#   + bật safety speed, accel, decel
#   + tắt right-of-way
#   + tắt check đèn đỏ
#   => xe không dừng vì đèn, không dừng vì priority
#      nhưng vẫn không "tốc biến", vẫn giữ vật lý an toàn.
IGNORE_TLS_MODE = 7

INIT_KEY = "special.initDone"


def reset_special_logic_state():
    """
    Reset param special.* khi reset environment.
    """
    if not traci.isLoaded():
        return

    for vid in traci.vehicle.getIDList():
        try:
            traci.vehicle.setParameter(vid, INIT_KEY, "0")
        except:
            pass


# =============================================================
def apply_special_bike_logic():
    """
    Áp dụng logic đặc biệt CHUẨN cho xe máy đặc biệt.
    Gọi mỗi simulation step *TRƯỚC* traci.simulationStep().
    """
    if not traci.isLoaded():
        return

    for vid in traci.vehicle.getIDList():
        try:
            vtype = traci.vehicle.getTypeID(vid)
        except traci.TraCIException:
            continue

        if vtype not in SPECIAL_TYPES:
            continue

        # Kiểm tra xem đã init chưa
        try:
            flag = traci.vehicle.getParameter(vid, INIT_KEY)
        except traci.TraCIException:
            flag = "0"

        if flag == "1":
            continue

        # Apply speedMode CHUẨN
        try:
            traci.vehicle.setSpeedMode(vid, IGNORE_TLS_MODE)
        except traci.TraCIException:
            pass

        # Đánh dấu đã init
        try:
            traci.vehicle.setParameter(vid, INIT_KEY, "1")
        except:
            pass
