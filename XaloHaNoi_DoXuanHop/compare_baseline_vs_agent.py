import numpy as np
import torch
import traci
import matplotlib.pyplot as plt
from matplotlib import font_manager
import os
from rl_environment import TrafficEnvironment
from rl_environment_no_penalty import TrafficEnvironment as TrafficEnvironmentNoPenalty
from train_dqn import DQN, flatten_obs, DEVICE

# Cấu hình font cho matplotlib để hiển thị tiếng Việt
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


class MetricsCollector:
    """Thu thập các metrics trong quá trình mô phỏng"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.queue_lengths = []
        self.waiting_times = []
        self.rewards = []
        self.step_queue_lengths = []
        self.step_waiting_times = []
        self.step_rewards = []
        self.episode_data = []  # Lưu dữ liệu từng episode để vẽ biểu đồ
        self.sim_times = []
    
    def collect_step(self, env: TrafficEnvironment, reward: float = None):
        """Thu thập metrics tại mỗi step"""
        queue = env._get_queue_length()
        waiting = env._get_waiting_time()
        
        total_queue = sum(queue)
        total_waiting = sum(waiting)
        
        self.step_queue_lengths.append(total_queue)
        self.step_waiting_times.append(total_waiting)
        if reward is not None:
            self.step_rewards.append(reward)
    
    def finalize_episode(self, sim_time: float = None):
        """Tổng hợp metrics cho episode"""
        if self.step_queue_lengths:
            self.queue_lengths.append({
                'mean': np.mean(self.step_queue_lengths),
                'max': np.max(self.step_queue_lengths),
                'total': np.sum(self.step_queue_lengths),
                'final': self.step_queue_lengths[-1],
                'all_steps': self.step_queue_lengths.copy()  # Lưu tất cả các giá trị để vẽ biểu đồ
            })
        
        if self.step_waiting_times:
            self.waiting_times.append({
                'mean': np.mean(self.step_waiting_times),
                'max': np.max(self.step_waiting_times),
                'total': np.sum(self.step_waiting_times),
                'final': self.step_waiting_times[-1],
                'all_steps': self.step_waiting_times.copy()
            })
        
        if self.step_rewards:
            self.rewards.append({
                'total': np.sum(self.step_rewards),
                'mean': np.mean(self.step_rewards),
                'min': np.min(self.step_rewards),
                'max': np.max(self.step_rewards),
                'all_steps': self.step_rewards.copy()
            })
        
        # Lưu dữ liệu episode
        self.episode_data.append({
            'queue': self.step_queue_lengths.copy(),
            'waiting': self.step_waiting_times.copy(),
            'reward': self.step_rewards.copy()
        })
        if sim_time is not None:
            self.sim_times.append(sim_time)
        
        # Reset step metrics
        self.step_queue_lengths = []
        self.step_waiting_times = []
        self.step_rewards = []
    
    def get_summary(self):
        """Tính toán tổng hợp metrics qua tất cả episodes"""
        summary = {}
        
        if self.queue_lengths:
            summary['queue_length'] = {
                'mean': np.mean([ep['mean'] for ep in self.queue_lengths]),
                'max': np.max([ep['max'] for ep in self.queue_lengths]),
                'total_mean': np.mean([ep['total'] for ep in self.queue_lengths]),
                'final_mean': np.mean([ep['final'] for ep in self.queue_lengths])
            }
        
        if self.waiting_times:
            summary['waiting_time'] = {
                'mean': np.mean([ep['mean'] for ep in self.waiting_times]),
                'max': np.max([ep['max'] for ep in self.waiting_times]),
                'total_mean': np.mean([ep['total'] for ep in self.waiting_times]),
                'final_mean': np.mean([ep['final'] for ep in self.waiting_times])
            }
        
        if self.rewards:
            summary['reward'] = {
                'total_mean': np.mean([ep['total'] for ep in self.rewards]),
                'mean_mean': np.mean([ep['mean'] for ep in self.rewards]),
                'min_mean': np.mean([ep['min'] for ep in self.rewards]),
                'max_mean': np.mean([ep['max'] for ep in self.rewards])
            }
        
        if self.sim_times:
            summary['sim_time'] = {
                'mean': np.mean(self.sim_times),
                'max': np.max(self.sim_times),
                'min': np.min(self.sim_times),
                'all': self.sim_times.copy()
            }
        
        # Thêm episode_data vào summary để vẽ biểu đồ
        summary['episode_data'] = self.episode_data
        
        return summary


def run_baseline(env: TrafficEnvironment, num_episodes: int = 5):
    """
    Chạy baseline: SUMO chạy với chương trình đèn giao thông mặc định
    (không có agent can thiệp - để SUMO tự động chuyển đèn theo chương trình mặc định)
    """
    print("\n" + "="*60)
    print("CHẠY BASELINE (Không có Agent)")
    print("="*60)
    
    collector = MetricsCollector()
    
    for ep in range(num_episodes):
        print(f"\nEpisode {ep + 1}/{num_episodes}")
        obs, _ = env.reset()
        
        # Lấy phase ban đầu từ SUMO (không set phase, để SUMO chạy mặc định)
        current_phase = traci.trafficlight.getPhase(env.tls_id)
        prev_phase = current_phase
        
        # Khởi tạo các giá trị để tính reward
        prev_queue = np.array(env._get_queue_length(), dtype=np.float32)
        prev_vehicle = np.array(env._get_vehicle_count(), dtype=np.float32)
        rt = 0.0  # Thời gian pha xanh hiện tại
        
        done = False
        step_count = 0
        duration_green = 5  # Tương tự như trong env.step()
        max_steps = 10000  # Giới hạn số bước để tránh vòng lặp vô hạn
        
        while not done:
            # Kiểm tra điều kiện kết thúc trước khi chạy step
            try:
                if traci.simulation.getMinExpectedNumber() == 0:
                    done = True
                    print(f"  Simulation kết thúc: Không còn xe trong hệ thống")
                    break
            except traci.TraCIException as e:
                print(f"  Warning: TraCI error khi kiểm tra vehicles: {e}")
                # Nếu traci lỗi, tiếp tục với logic bình thường
                pass
            
            # # Thêm giới hạn số bước để tránh vòng lặp vô hạn
            # if step_count >= max_steps:
            #     print(f"  Warning: Đạt giới hạn {max_steps} bước, kết thúc episode")
            #     done = True
            #     break
            
            # Chạy simulation step - SUMO sẽ tự động chuyển đèn theo chương trình mặc định
            env._run_step(duration_green)
            
            # Lấy phase hiện tại từ SUMO
            current_phase = traci.trafficlight.getPhase(env.tls_id)
            changed_phase = (current_phase != prev_phase)
            
            # Nếu đổi phase và là phase xanh mới, reset rt
            if changed_phase and current_phase in env.green_phases:
                rt = 0.0
            elif current_phase in env.green_phases:
                rt += duration_green
            
            # Lấy observation để tính reward
            observation = env._get_observation()
            current_queue = np.array(env._get_queue_length(), dtype=np.float32)
            current_vehicle = np.array(env._get_vehicle_count(), dtype=np.float32)
            
            # Kiểm tra phase unchanged (tương tự như trong env)
            phase_unchanged = env._check_phase_unchanged(
                prev_queue, prev_vehicle,
                current_queue, current_vehicle,
                current_phase
            )
            
            # Tính reward (giống như trong env._calculate_reward)
            reward = env._calculate_reward(observation, changed_phase, rt > 120, phase_unchanged)
            
            # Thu thập metrics
            collector.collect_step(env, reward)
            
            # Cập nhật giá trị cho lần sau
            prev_queue = current_queue
            prev_vehicle = current_vehicle
            prev_phase = current_phase
            
            done = traci.simulation.getMinExpectedNumber() == 0
            step_count += 1
            
            if step_count % 10 == 0:
                queue = sum(env._get_queue_length())
                waiting = sum(env._get_waiting_time())
                try:
                    vehicles_remaining = traci.simulation.getMinExpectedNumber()
                except traci.TraCIException:
                    vehicles_remaining = "N/A"
                print(f"  Step {step_count}: Phase={current_phase}, Reward={reward:.2f}, "
                      f"Queue={queue:.1f}, Waiting={waiting:.1f}s, "
                      f"Vehicles={vehicles_remaining}")
        
        try:
            sim_time = traci.simulation.getTime()
        except traci.TraCIException:
            sim_time = None
        collector.finalize_episode(sim_time=sim_time)
        if sim_time is not None:
            print(f"  Episode {ep + 1} hoàn thành. Thời gian mô phỏng: {sim_time:.1f}s, Steps: {step_count}")
        else:
            print(f"  Episode {ep + 1} hoàn thành. Steps: {step_count}")
    
    env.close()
    return collector.get_summary()


def run_with_agent(env: TrafficEnvironment, model_path: str, num_episodes: int = 5):
    """
    Chạy với agent: Agent điều khiển đèn giao thông
    """
    print("\n" + "="*60)
    print("CHẠY VỚI AGENT")
    print("="*60)
    
    # Load model
    obs, _ = env.reset()
    obs = flatten_obs(obs)
    input_dim = obs.shape[0]
    n_actions = env.action_space.n
    
    policy_net = DQN(input_dim, n_actions).to(DEVICE)
    # weights_only=False để tương thích với PyTorch 2.6+ (checkpoint có thể chứa numpy objects)
    policy_net.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=False))
    policy_net.eval()
    
    collector = MetricsCollector()
    
    for ep in range(num_episodes):
        print(f"\nEpisode {ep + 1}/{num_episodes}")
        obs, _ = env.reset()
        state = flatten_obs(obs)
        done = False
        step_count = 0
        max_steps = 10000  # Giới hạn số bước để tránh vòng lặp vô hạn
        
        while not done:
            # Agent chọn action (giống hệt evaluate_dqn.py)
            with torch.no_grad():
                state_t = torch.tensor(
                    state, dtype=torch.float32, device=DEVICE
                ).unsqueeze(0)
                q_values = policy_net(state_t)
                action = int(torch.argmax(q_values, dim=1).item())
            
            # Thực hiện action (giống hệt evaluate_dqn.py)
            next_obs, reward, done, info = env.step(action)
            next_state = flatten_obs(next_obs)
            
            # Thu thập metrics (SAU khi step, không ảnh hưởng đến logic)
            collector.collect_step(env, reward)
            
            # Cập nhật state (giống hệt evaluate_dqn.py)
            state = next_state
            step_count += 1
            
            # Dựa vào done từ env.step() để kết thúc (giống hệt evaluate_dqn.py)
            # Không cần break riêng, while loop sẽ tự kết thúc khi done=True
            
            # Debug print (chỉ để theo dõi, không ảnh hưởng logic)
            if step_count % 10 == 0:
                queue = sum(env._get_queue_length())
                waiting = sum(env._get_waiting_time())
                try:
                    vehicles_remaining = traci.simulation.getMinExpectedNumber()
                except traci.TraCIException:
                    vehicles_remaining = "N/A"
                print(f"  Step {step_count}: Action={action}, Reward={reward:.2f}, "
                      f"Queue={queue:.1f}, Waiting={waiting:.1f}s, "
                      f"Vehicles={vehicles_remaining}")
        
        try:
            sim_time = traci.simulation.getTime()
        except traci.TraCIException:
            sim_time = None
        collector.finalize_episode(sim_time=sim_time)
        if sim_time is not None:
            print(f"  Episode {ep + 1} hoàn thành. Thời gian mô phỏng: {sim_time:.1f}s, Steps: {step_count}")
        else:
            print(f"  Episode {ep + 1} hoàn thành. Steps: {step_count}")
    
    env.close()
    return collector.get_summary()


def plot_comparison(baseline_summary: dict, agent_summary: dict, save_path: str = "comparison_results.png"):
    """
    Vẽ biểu đồ so sánh giữa baseline và agent
    """
    fig = plt.figure(figsize=(14, 10))
    
    # 1. Biểu đồ cột so sánh Hàng đợi
    ax1 = plt.subplot(2, 2, 1)
    if 'queue_length' in baseline_summary and 'queue_length' in agent_summary:
        metrics = ['Mean Queue', 'Max Queue']
        baseline_values = [
            baseline_summary['queue_length']['mean'],
            baseline_summary['queue_length']['max'],
        ]
        agent_values = [
            agent_summary['queue_length']['mean'],
            agent_summary['queue_length']['max'],
        ]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, baseline_values, width, label='Baseline', color='#FF6B6B', alpha=0.8)
        bars2 = ax1.bar(x + width/2, agent_values, width, label='Agent', color='#4ECDC4', alpha=0.8)
        
        ax1.set_xlabel('Metrics', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Queue Length', fontsize=12, fontweight='bold')
        ax1.set_title('1. Queue Comparison', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics, rotation=15, ha='right')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Thêm giá trị trên các cột
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}', ha='center', va='bottom', fontsize=9)
    
    # 2. Biểu đồ cột so sánh Waiting Time - bỏ Total Wait
    ax2 = plt.subplot(2, 2, 2)
    if 'waiting_time' in baseline_summary and 'waiting_time' in agent_summary:
        metrics = ['Mean Wait', 'Max Wait']
        baseline_values = [
            baseline_summary['waiting_time']['mean'],
            baseline_summary['waiting_time']['max'],
        ]
        agent_values = [
            agent_summary['waiting_time']['mean'],
            agent_summary['waiting_time']['max'],
        ]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        bars1 = ax2.bar(x - width/2, baseline_values, width, label='Baseline', color='#FF6B6B', alpha=0.8)
        bars2 = ax2.bar(x + width/2, agent_values, width, label='Agent', color='#4ECDC4', alpha=0.8)
        
        ax2.set_xlabel('Metrics', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Waiting Time (s)', fontsize=12, fontweight='bold')
        ax2.set_title('2. Waiting Time Comparison', fontsize=14, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(metrics, rotation=15, ha='right')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Thêm giá trị trên các cột
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}', ha='center', va='bottom', fontsize=9)
    
    # 3. Biểu đồ thời gian kết thúc mô phỏng theo episode
    ax3 = plt.subplot(2, 2, 3)
    if 'sim_time' in baseline_summary and 'sim_time' in agent_summary:
        baseline_times = baseline_summary['sim_time']['all']
        agent_times = agent_summary['sim_time']['all']
        episodes = range(1, len(baseline_times) + 1)
        ax3.plot(episodes, baseline_times, 'o-', label='Baseline', linewidth=2, markersize=8, color='#FF6B6B')
        ax3.plot(episodes, agent_times, 's-', label='Agent', linewidth=2, markersize=8, color='#4ECDC4')
        ax3.set_xlabel('Episode', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Simulation end time (s)', fontsize=12, fontweight='bold')
        ax3.set_title('3. Simulation End Time', fontsize=14, fontweight='bold')
        ax3.legend(fontsize=11)
        ax3.grid(True, alpha=0.3)
    
    # 4. Biểu đồ đường Reward theo thời gian mô phỏng (đã làm mượt để dễ nhìn hơn)
    ax4 = plt.subplot(2, 2, 4)
    if 'episode_data' in baseline_summary and 'episode_data' in agent_summary:
        baseline_episodes = baseline_summary['episode_data']
        agent_episodes = agent_summary['episode_data']

        # Ghép reward của tất cả episodes lại thành chuỗi theo thời gian
        baseline_rewards_series = np.concatenate(
            [np.array(ep['reward'], dtype=np.float32) for ep in baseline_episodes if len(ep['reward']) > 0]
        ) if len(baseline_episodes) > 0 else np.array([])

        agent_rewards_series = np.concatenate(
            [np.array(ep['reward'], dtype=np.float32) for ep in agent_episodes if len(ep['reward']) > 0]
        ) if len(agent_episodes) > 0 else np.array([])

        # Hàm làm mượt chuỗi bằng trung bình trượt
        def smooth_series(series, window=20):
            if series.size < window:
                return np.arange(series.size), series
            kernel = np.ones(window, dtype=np.float32) / window
            smoothed = np.convolve(series, kernel, mode='valid')
            x = np.arange(len(smoothed))  # canh chỉnh lại trục X cho chuỗi đã làm mượt
            return x, smoothed

        # Vẽ reward thô với alpha nhỏ và reward đã làm mượt với đường đậm
        if baseline_rewards_series.size > 0:
            t_baseline_raw = np.arange(len(baseline_rewards_series))
            ax4.plot(
                t_baseline_raw,
                baseline_rewards_series,
                label='Baseline (raw)',
                linewidth=0.5,
                color='#FF6B6B',
                alpha=0.2,
            )
            x_b, baseline_smooth = smooth_series(baseline_rewards_series, window=20)
            ax4.plot(
                x_b,
                baseline_smooth,
                label='Baseline (smooth)',
                linewidth=2.0,
                color='#FF6B6B',
            )

        if agent_rewards_series.size > 0:
            t_agent_raw = np.arange(len(agent_rewards_series))
            ax4.plot(
                t_agent_raw,
                agent_rewards_series,
                label='Agent (raw)',
                linewidth=0.5,
                color='#4ECDC4',
                alpha=0.2,
            )
            x_a, agent_smooth = smooth_series(agent_rewards_series, window=20)
            ax4.plot(
                x_a,
                agent_smooth,
                label='Agent (smooth)',
                linewidth=2.0,
                color='#4ECDC4',
            )

        # Giới hạn trục Y theo percentile để tránh outlier làm biến dạng biểu đồ
        all_vals = np.concatenate(
            [baseline_rewards_series, agent_rewards_series]
        ) if baseline_rewards_series.size > 0 or agent_rewards_series.size > 0 else np.array([])
        if all_vals.size > 0:
            y_min = np.percentile(all_vals, 2)
            y_max = np.percentile(all_vals, 98)
            ax4.set_ylim(y_min, y_max)

        ax4.set_xlabel('Step (simulation time)', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Reward', fontsize=12, fontweight='bold')
        ax4.set_title('4. Reward over Simulation', fontsize=14, fontweight='bold')
        ax4.legend(fontsize=9)
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Đã lưu biểu đồ tại: {save_path}")
    plt.show()


def compare_results(baseline_summary: dict, agent_summary: dict):
    """
    So sánh và hiển thị kết quả giữa baseline và agent
    """
    print("\n" + "="*80)
    print("KẾT QUẢ SO SÁNH: BASELINE vs AGENT")
    print("="*80)
    
    # 1. Hàng đợi (Queue Length)
    print("\n1. HÀNG ĐỢI (Queue Length):")
    print("-" * 80)
    if 'queue_length' in baseline_summary and 'queue_length' in agent_summary:
        bl_q = baseline_summary['queue_length']
        ag_q = agent_summary['queue_length']
        
        print(f"{'Metric':<30} {'Baseline':<20} {'Agent':<20} {'Cải thiện':<15}")
        print("-" * 80)
        
        # Mean queue length
        bl_mean = bl_q['mean']
        ag_mean = ag_q['mean']
        improvement = ((bl_mean - ag_mean) / bl_mean * 100) if bl_mean > 0 else 0
        print(f"{'Trung bình':<30} {bl_mean:<20.2f} {ag_mean:<20.2f} {improvement:>13.2f}%")
        
        # Max queue length
        bl_max = bl_q['max']
        ag_max = ag_q['max']
        improvement_max = ((bl_max - ag_max) / bl_max * 100) if bl_max > 0 else 0
        print(f"{'Tối đa':<30} {bl_max:<20.2f} {ag_max:<20.2f} {improvement_max:>13.2f}%")
        
        # Final queue length
        bl_final = bl_q['final_mean']
        ag_final = ag_q['final_mean']
        improvement_final = ((bl_final - ag_final) / bl_final * 100) if bl_final > 0 else 0
        print(f"{'Cuối episode (TB)':<30} {bl_final:<20.2f} {ag_final:<20.2f} {improvement_final:>13.2f}%")
        
        # Kết luận
        if ag_mean < bl_mean:
            print(f"\n✓ Agent GIẢM hàng đợi trung bình {improvement:.2f}% so với baseline")
        else:
            print(f"\n✗ Agent TĂNG hàng đợi trung bình {abs(improvement):.2f}% so với baseline")
    
    # 2. Waiting Time
    print("\n2. THỜI GIAN CHỜ (Waiting Time):")
    print("-" * 80)
    if 'waiting_time' in baseline_summary and 'waiting_time' in agent_summary:
        bl_w = baseline_summary['waiting_time']
        ag_w = agent_summary['waiting_time']
        
        print(f"{'Metric':<30} {'Baseline':<20} {'Agent':<20} {'Cải thiện':<15}")
        print("-" * 80)
        
        # Mean waiting time
        bl_mean = bl_w['mean']
        ag_mean = ag_w['mean']
        improvement = ((bl_mean - ag_mean) / bl_mean * 100) if bl_mean > 0 else 0
        print(f"{'Trung bình (s)':<30} {bl_mean:<20.2f} {ag_mean:<20.2f} {improvement:>13.2f}%")
        
        # Max waiting time
        bl_max = bl_w['max']
        ag_max = ag_w['max']
        improvement_max = ((bl_max - ag_max) / bl_max * 100) if bl_max > 0 else 0
        print(f"{'Tối đa (s)':<30} {bl_max:<20.2f} {ag_max:<20.2f} {improvement_max:>13.2f}%")
        
        # Total waiting time
        bl_total = bl_w['total_mean']
        ag_total = ag_w['total_mean']
        improvement_total = ((bl_total - ag_total) / bl_total * 100) if bl_total > 0 else 0
        print(f"{'Tổng (TB)':<30} {bl_total:<20.2f} {ag_total:<20.2f} {improvement_total:>13.2f}%")
        
        # Final waiting time
        bl_final = bl_w['final_mean']
        ag_final = ag_w['final_mean']
        improvement_final = ((bl_final - ag_final) / bl_final * 100) if bl_final > 0 else 0
        print(f"{'Cuối episode (TB)':<30} {bl_final:<20.2f} {ag_final:<20.2f} {improvement_final:>13.2f}%")
        
        # Kết luận
        if ag_mean < bl_mean:
            print(f"\n✓ Agent GIẢM thời gian chờ trung bình {improvement:.2f}% so với baseline")
        else:
            print(f"\n✗ Agent TĂNG thời gian chờ trung bình {abs(improvement):.2f}% so với baseline")
    
    # 3. Reward
    print("\n3. REWARD:")
    print("-" * 80)
    if 'reward' in baseline_summary and 'reward' in agent_summary:
        bl_r = baseline_summary['reward']
        ag_r = agent_summary['reward']
        
        print(f"{'Metric':<30} {'Baseline':<20} {'Agent':<20} {'Chênh lệch':<15}")
        print("-" * 80)
        
        # Total reward
        bl_total = bl_r['total_mean']
        ag_total = ag_r['total_mean']
        diff = ag_total - bl_total
        print(f"{'Tổng (TB)':<30} {bl_total:<20.2f} {ag_total:<20.2f} {diff:>14.2f}")
        
        # Mean reward
        bl_mean = bl_r['mean_mean']
        ag_mean = ag_r['mean_mean']
        diff_mean = ag_mean - bl_mean
        print(f"{'Trung bình mỗi step':<30} {bl_mean:<20.2f} {ag_mean:<20.2f} {diff_mean:>14.2f}")
        
        # Kết luận
        if ag_total > bl_total:
            print(f"\n✓ Agent có reward TỐT HƠN {diff:.2f} điểm so với baseline")
        else:
            print(f"\n✗ Agent có reward THẤP HƠN {abs(diff):.2f} điểm so với baseline")
    
    # Tổng kết
    print("\n" + "="*80)
    print("TỔNG KẾT:")
    print("="*80)
    
    improvements = []
    if 'queue_length' in baseline_summary and 'queue_length' in agent_summary:
        bl_q_mean = baseline_summary['queue_length']['mean']
        ag_q_mean = agent_summary['queue_length']['mean']
        if bl_q_mean > 0:
            q_improvement = (bl_q_mean - ag_q_mean) / bl_q_mean * 100
            improvements.append(('Hàng đợi', q_improvement))
    
    if 'waiting_time' in baseline_summary and 'waiting_time' in agent_summary:
        bl_w_mean = baseline_summary['waiting_time']['mean']
        ag_w_mean = agent_summary['waiting_time']['mean']
        if bl_w_mean > 0:
            w_improvement = (bl_w_mean - ag_w_mean) / bl_w_mean * 100
            improvements.append(('Thời gian chờ', w_improvement))
    
    if 'reward' in baseline_summary and 'reward' in agent_summary:
        bl_r_total = baseline_summary['reward']['total_mean']
        ag_r_total = agent_summary['reward']['total_mean']
        r_diff = ag_r_total - bl_r_total
        improvements.append(('Reward', r_diff))
    
    for metric_name, value in improvements:
        if metric_name == 'Reward':
            if value > 0:
                print(f"✓ {metric_name}: Agent tốt hơn {value:.2f} điểm")
            else:
                print(f"✗ {metric_name}: Agent kém hơn {abs(value):.2f} điểm")
        else:
            if value > 0:
                print(f"✓ {metric_name}: Agent giảm {value:.2f}%")
            else:
                print(f"✗ {metric_name}: Agent tăng {abs(value):.2f}%")
    
    # Kết luận cuối cùng
    positive_count = sum(1 for _, v in improvements if v > 0)
    if positive_count == len(improvements):
        print("\n🎉 Agent HOÀN TOÀN TỐT HƠN baseline trên tất cả các tiêu chí!")
    elif positive_count > len(improvements) / 2:
        print("\n✅ Agent TỐT HƠN baseline trên đa số các tiêu chí")
    elif positive_count > 0:
        print("\n⚠️  Agent có một số cải thiện nhưng chưa hoàn toàn tốt hơn baseline")
    else:
        print("\n❌ Agent CHƯA TỐT HƠN baseline trên các tiêu chí đánh giá")


def main():
    """
    Hàm chính: Chạy so sánh baseline vs agent
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='So sánh Baseline vs Agent')
    parser.add_argument('--model', type=str, default='dqn_traffic.pt',
                        help='Đường dẫn đến file model (default: dqn_traffic.pt)')
    parser.add_argument('--route_file', type=str, default='SumoCfg/balance.rou.xml',
                        help='Đường dẫn đến file model (default: dqn_traffic.pt)')
    parser.add_argument('--episodes', type=int, default=1,
                        help='Số episodes để chạy mỗi phương pháp (default: 5)')
    parser.add_argument('--gui', action='store_true',
                        help='Hiển thị SUMO GUI (default: False)')
    parser.add_argument('--config', type=str, default='SumoCfg/cross.sumocfg',
                        help='Đường dẫn đến file config SUMO')
    parser.add_argument('--save-plot', type=str, default='comparison_results.png',
                        help='Tên file để lưu biểu đồ (default: comparison_results.png)')
    parser.add_argument('--penalty', type=str, default='True',
                        help='Có bonus hay không (default: True)')
    parser.add_argument('--step-length', type=float, default=1.0,
                        help='Bước thời gian mô phỏng (default: 1.0)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("SO SÁNH BASELINE vs AGENT")
    print("="*80)
    print(f"Model: {args.model}")
    print(f"Số episodes: {args.episodes}")
    print(f"GUI: {args.gui}")
    print(f"Config: {args.config}")
    print(f"Lưu biểu đồ tại: {args.save_plot}")
    print(f"Penalty: {args.penalty}")
    print(f"Step length: {args.step_length}")
    if args.penalty == 'True':  
        print("load environment with penalty")
        # Chạy baseline
        baseline_env = TrafficEnvironment(
            config_file=args.config,
            gui=args.gui,
            step_length=args.step_length,
            route_file=args.route_file
        )
        
        # Chạy với agent
        agent_env = TrafficEnvironment(
            config_file=args.config,
            # gui=args.gui,
            gui=True,
            step_length=args.step_length,
            route_file=args.route_file
        )
    elif args.penalty == 'False':
        print("load environment without penalty")
        baseline_env = TrafficEnvironmentNoPenalty(
            config_file=args.config,
            gui=args.gui,
            step_length=args.step_length,
            route_file=args.route_file
        )

        agent_env = TrafficEnvironmentNoPenalty(
            config_file=args.config,
            gui=args.gui,
            step_length=args.step_length,
            route_file=args.route_file
        )
    baseline_summary = run_baseline(baseline_env, num_episodes=args.episodes)
    agent_summary = run_with_agent(agent_env, args.model, num_episodes=args.episodes)
    
    # So sánh kết quả
    compare_results(baseline_summary, agent_summary)
    
    # Vẽ biểu đồ
    plot_comparison(baseline_summary, agent_summary, save_path=args.save_plot)


if __name__ == "__main__":
    main()

