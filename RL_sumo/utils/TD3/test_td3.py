# test_td3.py
# ============================================
# LOAD VÀ TEST MODEL TD3 CHO SUMO TRAFFIC (J2)
# ============================================

import os
import time
import numpy as np

from stable_baselines3 import TD3
from utils.sumo_env_td3 import SumoTrafficEnvTD3


def main():
    # ============================================
    # 1) CHỌN MODEL ĐỂ TEST
    # ============================================
    # ✅ Model cuối cùng sau khi train (luôn được save trong train_td3.py)
    MODEL_PATH = r"td3_sumo_j2_step_40000.zip"

    # ❗ Nếu muốn test checkpoint theo step (auto-save),
    #    thì sửa MODEL_PATH lại thành 1 trong các file sau (nếu đã train đủ bước):
    # MODEL_PATH = r"F:\new_network\new_road\model\td3_sumo_j2_step_1000.zip"
    # MODEL_PATH = r"F:\new_network\new_road\model\td3_sumo_j2_step_2000.zip"
    # MODEL_PATH = r"F:\new_network\new_road\model\td3_sumo_j2_step_3000.zip"
    # ...

    if not os.path.exists(MODEL_PATH):
        print("❌ MODEL KHÔNG TỒN TẠI:", MODEL_PATH)
        print("   ➜ Kiểm tra lại đường dẫn hoặc xem trong thư mục model có file .zip nào.")
        return

    print("📦 Loading model từ:", MODEL_PATH)

    # ============================================
    # 2) TẠO ENV SUMO
    #    (KHÔNG TRUYỀN use_gui VÌ ENV KHÔNG NHẬN THAM SỐ NÀY)
    # ============================================
    env = SumoTrafficEnvTD3()

    # ============================================
    # 3) LOAD MODEL
    # ============================================
    # device="cpu" cho chắc ăn, test không cần GPU
    model = TD3.load(MODEL_PATH, env=env, device="cpu")
    print("✅ Model loaded thành công!")

    # ============================================
    # 4) TEST MODEL TRONG 1 EPISODE
    # ============================================
    obs, info = env.reset()
    done = False
    total_reward = 0.0
    step_count = 0

    # chỉnh để xem chậm / nhanh
    SLEEP_SEC = 0.05  # = 50ms, muốn nhanh hơn thì giảm xuống 0.0 hoặc 0.01

    print("🎬 Bắt đầu chạy 1 episode với policy đã train...")

    while not done:
        # Lấy action từ model (deterministic=True => không nhiễu, dùng đúng policy đã học)
        action, _ = model.predict(obs, deterministic=True)

        # Env Gymnasium: trả về obs, reward, terminated, truncated, info
        obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated
        total_reward += float(reward)
        step_count += 1

        # In nhẹ cho debug (có thể tắt nếu spam quá)
        # print(f"Step {step_count} | reward = {reward:.3f}")

        # Làm chậm lại để dễ quan sát GUI (nếu env dùng SUMO-GUI)
        if SLEEP_SEC > 0:
            time.sleep(SLEEP_SEC)

    print("🏁 Episode kết thúc!")
    print(f"   ➤ Số bước:       {step_count}")
    print(f"   ➤ Total reward:  {total_reward:.3f}")

    # Nếu env có trả sim_time trong info lúc cuối thì in thêm
    if isinstance(info, dict) and "sim_time" in info:
        sim_time = info["sim_time"]
        print(f"   ➤ Thời gian mô phỏng: {sim_time:.1f} s (~{sim_time/60:.1f} phút)")

    env.close()


if __name__ == "__main__":
    main()
