import numpy as np
import torch
import traci
from rl_environment import TrafficEnvironment
from rl_environment_no_penalty import TrafficEnvironment as TrafficEnvironmentNoPenalty
from train_dqn import DQN, flatten_obs, DEVICE


def evaluate_dqn(
    model_path: str = "dqn_traffic.pt",
    route_file: str = 'SumoCfg/balance.rou.xml',
    max_episodes: int = 5,
    env = TrafficEnvironment(gui=True, route_file='SumoCfg/balance.rou.xml'),

):
    """
    Chạy mô phỏng với sumo-gui, dùng policy đã train (greedy, không epsilon).
    """
    # Dùng gui=True để xem giao diện SUMO
    # env = TrafficEnvironment(gui=True, route_file=route_file)

    # Lấy kích thước input và số action giống như khi train
    obs, _ = env.reset()
    obs = flatten_obs(obs)
    input_dim = obs.shape[0]
    n_actions = env.action_space.n

    # Khởi tạo mạng và load trọng số
    policy_net = DQN(input_dim, n_actions).to(DEVICE)
    # weights_only=False để tương thích với PyTorch 2.6+ (checkpoint có thể chứa numpy objects)
    policy_net.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=False))
    policy_net.eval()

    for ep in range(max_episodes):
        obs, _ = env.reset()
        state = flatten_obs(obs)
        done = False
        ep_reward = 0.0

        print(f"=== Evaluation episode {ep + 1}/{max_episodes} ===")

        while not done:
            with torch.no_grad():
                state_t = torch.tensor(
                    state, dtype=torch.float32, device=DEVICE
                ).unsqueeze(0)
                q_values = policy_net(state_t)
                action = int(torch.argmax(q_values, dim=1).item())

            next_obs, reward, done, info = env.step(action)
            # print(info[0], info[1], info[2], q_values)
            next_state = flatten_obs(next_obs)

            state = next_state
            ep_reward += reward
            print(f'Reward: {reward:.2f} , Action: {action}, Queue: {sum(env._get_queue_length()):.1f}, Waiting: {sum(env._get_waiting_time()):.1f} Vehicle: {sum(env._get_vehicle_count()):.1f} q_values: {q_values.cpu().numpy()[0]}')
            # print(f'queue: {env._get_queue_length()}, vehicle: {env._get_vehicle_count()}, waiting: {env._get_waiting_time()}')
            print(info[1])

        print(f"Episode {ep + 1} total reward: {ep_reward:.2f}")
    print(f"Time: {traci.simulation.getTime()}")
    env.close()


if __name__ == "__main__":
    # Chỉnh số episode evaluation nếu cần
    # evaluate_dqn(
    #     model_path="Pretrain/dqn_traffic_balance_best.pt",
    #     max_episodes=1,
    #     env=TrafficEnvironment(gui=True, route_file='SumoCfg/test.rou.xml', step_length=1)
    # )

    evaluate_dqn(
        model_path="Pretrain_no_penalty_phases/dqn_traffic_no_penalty_balance_best.pt",
        max_episodes=1,
        env=TrafficEnvironmentNoPenalty(gui=True, route_file='SumoCfg/test.rou.xml', step_length=1)
    )



