from stable_baselines3.common.callbacks import CheckpointCallback
import os
import glob

class CustomCheckpointCallback(CheckpointCallback):
    """
    Một callback tùy chỉnh (custom) để lưu model, VecNormalize stats,
    và Replay Buffers vào các thư mục riêng biệt.
    
    Chỉ giữ lại checkpoint MỚI NHẤT để tiết kiệm dung lượng đĩa.
    """
    def __init__(self, 
                 save_freq: int, 
                 name_prefix: str,
                 checkpoint_path: str,    # <-- Đường dẫn cho model .zip
                 vecnormalize_path: str,  # <-- Đường dẫn cho vecnormalize .pkl
                 replay_buffer_path: str, # <-- Đường dẫn cho replay_buffer .pkl
                 verbose: int = 1):      # Bật verbose=1 để xem log
        
        # Gọi hàm khởi tạo của lớp cha
        super().__init__(
            save_freq=save_freq,
            save_path=checkpoint_path,
            name_prefix=name_prefix,
            save_vecnormalize=False,  # <-- Tắt logic của cha
            save_replay_buffer=False, # <-- Tắt logic của cha
            verbose=verbose
        )
        
        # Lưu các đường dẫn mới của chúng ta
        self.checkpoint_path = checkpoint_path
        self.vecnormalize_path = vecnormalize_path
        self.replay_buffer_path = replay_buffer_path
        
        # Tự động tạo các thư mục này nếu chúng chưa tồn tại
        os.makedirs(self.checkpoint_path, exist_ok=True)
        os.makedirs(self.vecnormalize_path, exist_ok=True)
        os.makedirs(self.replay_buffer_path, exist_ok=True)

    def _on_step(self) -> bool:
        """
        Được gọi sau mỗi bước trong môi trường.
        Lưu checkpoint khi đạt save_freq.
        """
        # Kiểm tra xem đã đến lúc lưu chưa
        if self.n_calls % self.save_freq == 0:
            
            # === XÓA CÁC FILE CŨ (CHỈ GIỮ FILE MỚI NHẤT) ===
            self._cleanup_old_checkpoints()

            
            # === 1. Lưu Model Checkpoint (.zip) ===
            model_path = os.path.join(
                self.checkpoint_path, 
                f"{self.name_prefix}_{self.num_timesteps}_steps"
            )
            self.model.save(model_path)
            if self.verbose > 0:
                print(f"💾 Đã lưu model checkpoint: {model_path}.zip")

            # === 2. Lưu VecNormalize Stats (.pkl) ===
            if hasattr(self.model, "get_vec_normalize_env"):
                vec_normalize_env = self.model.get_vec_normalize_env()
                if vec_normalize_env is not None:
                    stats_path = os.path.join(
                        self.vecnormalize_path, 
                        f"{self.name_prefix}_vecnormalize_{self.num_timesteps}_steps.pkl"
                    )
                    vec_normalize_env.save(stats_path)
                    if self.verbose > 0:
                        print(f"📊 Đã lưu VecNormalize stats: {stats_path}")

            # === 3. Lưu Replay Buffer (.pkl) ===
            # (Chỉ dành cho các model Off-policy như DQN)
            if hasattr(self.model, "replay_buffer") and self.model.replay_buffer is not None:
                buffer_path = os.path.join(
                    self.replay_buffer_path, 
                    f"{self.name_prefix}_replay_buffer_{self.num_timesteps}_steps.pkl"
                )
                try:
                    self.model.save_replay_buffer(buffer_path)
                    if self.verbose > 0:
                        print(f"♻️ Đã lưu Replay Buffer: {buffer_path}")
                except Exception as e:
                    if self.verbose > 0:
                        print(f"⚠️ Không thể lưu replay buffer: {e}")

        return True  # Tiếp tục huấn luyện

    def _cleanup_old_checkpoints(self):
        """
        Xóa các checkpoint cũ, chỉ giữ lại file mới nhất.
        """
        # Định nghĩa các pattern tìm kiếm
        patterns = {
            "model": os.path.join(self.checkpoint_path, f"{self.name_prefix}_*_steps.zip"),
            "vecnormalize": os.path.join(self.vecnormalize_path, f"{self.name_prefix}_vecnormalize_*_steps.pkl"),
            "replay": os.path.join(self.replay_buffer_path, f"{self.name_prefix}_replay_buffer_*_steps.pkl")
        }
        
        for file_type, pattern in patterns.items():
            # Tìm tất cả các file khớp với pattern
            files = glob.glob(pattern)
            
            if files:
                # Sắp xếp theo thời gian sửa đổi (cũ nhất -> mới nhất)
                files.sort(key=os.path.getmtime)
                
                # Xóa tất cả file TRỪ file mới nhất (nếu có nhiều hơn 1 file)
                for old_file in files[:-2]:
                    try:
                        os.remove(old_file)
                        if self.verbose > 1:
                            print(f"🗑️ Đã xóa {file_type} cũ: {os.path.basename(old_file)}")
                    except Exception as e:
                        if self.verbose > 0:
                            print(f"⚠️ Không thể xóa {old_file}: {e}")