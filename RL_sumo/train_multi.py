import multiprocessing
import os

def train_model(algo, log, seed, num_env):
    os.system(
        f"python train.py \
            --algo {algo} \
            --log_name {log} \
            --steps 1000000 \
            --device cuda \
            --save_freq_timesteps 1000 \
            --seed {seed} \
            --NUM_ENVS {num_env} \
            --clustering \
            --weight_for_scenes [0,1,0]\
            "
    )
# --weight_for_scenes [0.6,0.2,0.2] --period_start_at 0\
if __name__ == "__main__":
    configs = [
        # ("DQN", "DQN", 300, 4),
        #("PPO", "PPO", 0, 5),
        ("A2C", "A2C", 2000, 20),  
    ]

    processes = []
    for algo, log, seed, num_env in configs:
        p = multiprocessing.Process(target=train_model, args=(algo, log, seed, num_env))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()
