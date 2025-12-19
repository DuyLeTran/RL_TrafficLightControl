import os
from pathlib import Path

# Lấy đường dẫn tuyệt đối của project root
PROJECT_ROOT = Path(__file__).parent.resolve()

# LOG_DIR
LOG_DIR = "logs"

# CLASSIC CONFIG (3-phase)
CLASSIC_CONFIG = {
    "sumocfg":  str(PROJECT_ROOT / "utils" / "environments" / "edited_env" / "env.sumocfg"),
    "tls_id": "J25",
    "env_class": "CLASSIC",
    "route_file": "balance.rou.xml"
}

# TD3 CONFIG (2-phase)
TD3_CONFIG = {
    "sumocfg": str(PROJECT_ROOT / "utils" / "environments" / "2_direction_intersection" / "1.sumocfg"),
    "tls_id": "J3", 
    "env_class":  "TD3",
    "route_file": "1.rou.xml"
}

# Print để verify
if __name__ == "__main__": 
    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"CLASSIC sumocfg: {CLASSIC_CONFIG['sumocfg']}")
    print(f"  Exists: {Path(CLASSIC_CONFIG['sumocfg']).exists()}")
    print(f"TD3 sumocfg: {TD3_CONFIG['sumocfg']}")
    print(f"  Exists: {Path(TD3_CONFIG['sumocfg']).exists()}")