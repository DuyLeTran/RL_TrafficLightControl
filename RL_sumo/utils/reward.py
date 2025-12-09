# # =============================================================
# # REWARD.PY — BẢN SỬA HOÀN CHỈNH (CHUẨN, ỔN ĐỊNH, MODEL HỌC ĐƯỢC)
# # =============================================================
# import traci

# # ==============================
# # CẤU HÌNH MẠNG
# # ==============================
# MAIN_PREFIX = ["-E2", "-E4"]     # match cả -E2, -E2_0, -E2_M0,...
# SIDE_PREFIX = ["-E3"]            # đường cắt

# def is_main(edge: str):
#     return any(edge.startswith(p) for p in MAIN_PREFIX)

# def is_side(edge: str):
#     return any(edge.startswith(p) for p in SIDE_PREFIX)

# # ==============================
# # THAM SỐ
# # ==============================
# HALT_SPEED = 0.1

# # FLOW (xe qua nút)
# FLOW_MAIN = 1.0
# FLOW_SIDE = 2.0

# # PHẠT QUEUE
# PEN_HALT_MAIN = 0.1
# PEN_HALT_SIDE = 0.2

# # PHẠT ĐỔI PHA
# CHANGE_PEN = 0.3

# # PHẠT WAIT NHẸ (có giới hạn)
# WAIT_THRESHOLD = 40.0
# WAIT_SCALE = 0.05   # rất nhẹ

# # ANTI-STARVE (nhẹ – không phá huỷ reward)
# STARVE_T1 = 25.0
# STARVE_T2 = 45.0
# STARVE_MAIN_1 = 0.3
# STARVE_MAIN_2 = 0.6
# STARVE_SIDE_1 = 0.8
# STARVE_SIDE_2 = 1.5

# DEBUG = True

# # TRACK
# _prev_edge = {}
# _prev_ids = set()


# # =============================================================
# def reset_reward_state():
#     global _prev_ids, _prev_edge
#     _prev_ids = set()
#     _prev_edge = {}


# # =============================================================
# def compute_reward(obs, phase_changed):
#     global _prev_ids, _prev_edge

#     # ==============================
#     # 1) XE HIỆN TẠI
#     # ==============================
#     ids = set(traci.vehicle.getIDList())
#     exited = _prev_ids - ids       # QUAN TRỌNG: xe biến mất khỏi mạng

#     # ==============================
#     # 2) ĐẾM XE QUA NÚT (FLOW)
#     # ==============================
#     pass_main = 0
#     pass_side = 0

#     for vid in exited:
#         prev = _prev_edge.get(vid, "")
#         if is_main(prev):
#             pass_main += 1
#         elif is_side(prev):
#             pass_side += 1

#     # FLOW reward
#     R_flow = pass_main * FLOW_MAIN + pass_side * FLOW_SIDE

#     # ==============================
#     # 3) QUEUE / HALT
#     # ==============================
#     q_main = 0
#     q_side = 0

#     # theo từng hướng (để anti-starve)
#     wait_main = 0
#     wait_side = 0

#     new_map = {}

#     for vid in ids:
#         try:
#             edge = traci.vehicle.getRoadID(vid)
#             speed = traci.vehicle.getSpeed(vid)
#             wt = traci.vehicle.getAccumulatedWaitingTime(vid)
#         except:
#             continue

#         new_map[vid] = edge

#         if speed < HALT_SPEED:
#             if is_main(edge):
#                 q_main += 1
#             elif is_side(edge):
#                 q_side += 1

#         if is_main(edge) and wt > wait_main:
#             wait_main = wt
#         if is_side(edge) and wt > wait_side:
#             wait_side = wt

#     R_queue = -q_main * PEN_HALT_MAIN - q_side * PEN_HALT_SIDE

#     # ==============================
#     # 4) PHẠT WAIT NHẸ – CÓ GIỚI HẠN
#     # ==============================
#     max_wait = max(wait_main, wait_side)

#     if max_wait > WAIT_THRESHOLD:
#         excess = max_wait - WAIT_THRESHOLD
#         R_wait = -WAIT_SCALE * excess
#     else:
#         R_wait = 0.0

#     # ==============================
#     # 5) ANTI-STARVE — NHẸ, KHÔNG PHÁ RL
#     # ==============================
#     R_starve = 0.0

#     if wait_main > STARVE_T2:
#         R_starve -= (STARVE_MAIN_1 + STARVE_MAIN_2)
#     elif wait_main > STARVE_T1:
#         R_starve -= STARVE_MAIN_1

#     if wait_side > STARVE_T2:
#         R_starve -= (STARVE_SIDE_1 + STARVE_SIDE_2)
#     elif wait_side > STARVE_T1:
#         R_starve -= STARVE_SIDE_1

#     # ==============================
#     # 6) PHẠT ĐỔI PHA
#     # ==============================
#     R_change = -CHANGE_PEN if phase_changed else 0.0

#     # ==============================
#     # 7) TỔNG
#     # ==============================
#     reward = R_flow + R_queue + R_wait + R_change + R_starve

#     # ==============================
#     # DEBUG
#     # ==============================
#     if DEBUG:
#         print("\n===== REWARD FIXED =====")
#         print(f"pass_main = {pass_main}, pass_side = {pass_side}")
#         print(f"q_main = {q_main}, q_side = {q_side}")
#         print(f"wait_main = {wait_main:.1f}, wait_side = {wait_side:.1f}")
#         print(f"R_flow   = {R_flow:+.3f}")
#         print(f"R_queue  = {R_queue:+.3f}")
#         print(f"R_wait   = {R_wait:+.3f}")
#         print(f"R_change = {R_change:+.3f}")
#         print(f"R_starve = {R_starve:+.3f}")
#         print(f"TOTAL    = {reward:+.3f}")

#     # ==============================
#     # UPDATE TRACK
#     # ==============================
#     _prev_ids = ids
#     _prev_edge = new_map

#     return reward, float(q_main + q_side), float(max_wait)
# =============================================================
# REWARD.PY — BẢN MŨ 1.25 CHO SIDE, ỔN ĐỊNH, MODEL HỌC ĐƯỢC
# =============================================================
import traci

# ==============================
# CẤU HÌNH MẠNG
# ==============================
MAIN_PREFIX = ["-E2", "-E4"]     # match cả -E2, -E2_0,...
SIDE_PREFIX = ["-E3"]            # đường cắt

def is_main(edge: str):
    return any(edge.startswith(p) for p in MAIN_PREFIX)

def is_side(edge: str):
    return any(edge.startswith(p) for p in SIDE_PREFIX)

# ==============================
# THAM SỐ
# ==============================
HALT_SPEED = 0.1

FLOW_MAIN = 1.0     # main giữ tuyến tính
EXP_SIDE = 1.25      # side dùng mũ

# PHẠT QUEUE
PEN_HALT_MAIN = 0.1
PEN_HALT_SIDE = 0.2

# PHẠT ĐỔI PHA
CHANGE_PEN = 0.3

# PHẠT WAIT NHẸ
WAIT_THRESHOLD = 40.0
WAIT_SCALE = 0.05

# ANTI-STARVE
STARVE_T1 = 25.0
STARVE_T2 = 45.0
STARVE_MAIN_1 = 0.3
STARVE_MAIN_2 = 0.6
STARVE_SIDE_1 = 0.8
STARVE_SIDE_2 = 1.5

DEBUG = True

# TRACK
_prev_edge = {}
_prev_ids = set()

# =============================================================
def reset_reward_state():
    global _prev_ids, _prev_edge
    _prev_ids = set()
    _prev_edge = {}

# =============================================================
def compute_reward(obs, phase_changed):
    global _prev_ids, _prev_edge

    # ==============================
    # 1) XE HIỆN TẠI
    # ==============================
    ids = set(traci.vehicle.getIDList())
    exited = _prev_ids - ids   # xe rời mạng thật sự

    # ==============================
    # 2) FLOW — MAIN tuyến tính, SIDE mũ 1.25
    # ==============================
    pass_main = 0
    pass_side = 0

    for vid in exited:
        prev = _prev_edge.get(vid, "")
        if is_main(prev):
            pass_main += 1
        elif is_side(prev):
            pass_side += 1

    # FLOW mới:
    # MAIN = tuyến tính
    # SIDE = mũ 1.25
    R_flow = (pass_main * FLOW_MAIN) + (pass_side ** EXP_SIDE)

    # ==============================
    # 3) QUEUE / HALT
    # ==============================
    q_main = 0
    q_side = 0

    wait_main = 0
    wait_side = 0

    new_map = {}

    for vid in ids:
        try:
            edge = traci.vehicle.getRoadID(vid)
            speed = traci.vehicle.getSpeed(vid)
            wt = traci.vehicle.getAccumulatedWaitingTime(vid)
        except:
            continue

        new_map[vid] = edge

        if speed < HALT_SPEED:
            if is_main(edge):
                q_main += 1
            elif is_side(edge):
                q_side += 1

        if is_main(edge) and wt > wait_main:
            wait_main = wt
        if is_side(edge) and wt > wait_side:
            wait_side = wt

    R_queue = -q_main * PEN_HALT_MAIN - q_side * PEN_HALT_SIDE

    # ==============================
    # 4) PHẠT WAIT
    # ==============================
    max_wait = max(wait_main, wait_side)

    if max_wait > WAIT_THRESHOLD:
        excess = max_wait - WAIT_THRESHOLD
        R_wait = -WAIT_SCALE * excess
    else:
        R_wait = 0.0

    # ==============================
    # 5) ANTI-STARVE
    # ==============================
    R_starve = 0.0

    # main
    if wait_main > STARVE_T2:
        R_starve -= (STARVE_MAIN_1 + STARVE_MAIN_2)
    elif wait_main > STARVE_T1:
        R_starve -= STARVE_MAIN_1

    # side
    if wait_side > STARVE_T2:
        R_starve -= (STARVE_SIDE_1 + STARVE_SIDE_2)
    elif wait_side > STARVE_T1:
        R_starve -= STARVE_SIDE_1

    # ==============================
    # 6) PHẠT ĐỔI PHA
    # ==============================
    R_change = -CHANGE_PEN if phase_changed else 0.0

    # ==============================
    # 7) TỔNG REWARD
    # ==============================
    reward = R_flow + R_queue + R_wait + R_change + R_starve

    # ==============================
    # DEBUG
    # ==============================
    if DEBUG:
        print("\n===== REWARD FIXED (SIDE MŨ 1.25) =====")
        print(f"pass_main = {pass_main}, pass_side = {pass_side}")
        print(f"q_main = {q_main}, q_side = {q_side}")
        print(f"wait_main = {wait_main:.1f}, wait_side = {wait_side:.1f}")
        print(f"R_flow   = {R_flow:+.3f}")
        print(f"R_queue  = {R_queue:+.3f}")
        print(f"R_wait   = {R_wait:+.3f}")
        print(f"R_change = {R_change:+.3f}")
        print(f"R_starve = {R_starve:+.3f}")
        print(f"TOTAL    = {reward:+.3f}")

    # ==============================
    # UPDATE TRACK
    # ==============================
    _prev_ids = ids
    _prev_edge = new_map

    return reward, float(q_main + q_side), float(max_wait)
