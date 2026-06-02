import queue
import time
import numpy as np
from scipy.signal import butter, lfilter_zi, lfilter
from ckas_udp import CKASController

class WashoutFilter:
    def __init__(self, dt=0.05):
        self.dt = dt
        # Hệ số Scale tùy chỉnh để giới hạn biên độ cho nền tảng CKAS
        self.scale_trans = 0.1 
        self.scale_rot = 0.5   
        
        # 1. Kênh Translation: High-pass filter bậc 3 (Loại bỏ gia tốc không đổi/trọng lực)
        self.b_hp_trans, self.a_hp_trans = butter(3, 0.5, btype='highpass', fs=1/dt)
        self.zi_hp_trans = [lfilter_zi(self.b_hp_trans, self.a_hp_trans) for _ in range(3)]
        
        # 2. Kênh Rotation: High-pass filter bậc 3
        self.b_hp_rot, self.a_hp_rot = butter(3, 0.5, btype='highpass', fs=1/dt)
        self.zi_hp_rot = [lfilter_zi(self.b_hp_rot, self.a_hp_rot) for _ in range(3)]
        
        # 3. Kênh Tilt-coordination: Low-pass filter bậc 2 áp dụng lên gia tốc tịnh tiến
        # Để quy đổi gia tốc (Surge, Sway) thành góc nghiêng (Pitch, Roll) giả lập trọng lực.
        self.b_lp_tilt, self.a_lp_tilt = butter(2, 0.5, btype='lowpass', fs=1/dt)
        self.zi_lp_tilt = [lfilter_zi(self.b_lp_tilt, self.a_lp_tilt) for _ in range(2)] # X và Y
        
        # Trạng thái tích phân để tính vận tốc, vị trí từ gia tốc (sau high-pass)
        self.vel = np.zeros(3)
        self.pos = np.zeros(3)

    def process(self, accel, gyro):
        """
        accel: (ax, ay, az) - m/s^2 (Gia tốc Surge, Sway, Heave)
        gyro: (wx, wy, wz) - rad/s (Vận tốc góc Roll, Pitch, Yaw)
        """
        # --- 1. Xử lý Translation ---
        # High-pass filter gia tốc
        hp_accel = np.zeros(3)
        for i in range(3):
            val, self.zi_hp_trans[i] = lfilter(self.b_hp_trans, self.a_hp_trans, [accel[i]], zi=self.zi_hp_trans[i])
            hp_accel[i] = val[0]
            
        # Tích phân 2 lần để ra vị trí (Position) x, y, z
        self.vel += hp_accel * self.dt
        self.pos += self.vel * self.dt
        
        # --- 2. Xử lý Rotation ---
        # High-pass filter vận tốc góc
        hp_gyro = np.zeros(3)
        for i in range(3):
            val, self.zi_hp_rot[i] = lfilter(self.b_hp_rot, self.a_hp_rot, [gyro[i]], zi=self.zi_hp_rot[i])
            hp_gyro[i] = val[0]
            
        # --- 3. Xử lý Tilt-Coordination ---
        # Low-pass filter gia tốc tịnh tiến X, Y
        lp_accel = np.zeros(2)
        for i in range(2):
            val, self.zi_lp_tilt[i] = lfilter(self.b_lp_tilt, self.a_lp_tilt, [accel[i]], zi=self.zi_lp_tilt[i])
            lp_accel[i] = val[0]
            
        # Quy đổi gia tốc thấp tầng (Surge, Sway) sang Pitch, Roll nghiêng (g = 9.81)
        tilt_pitch = np.arcsin(np.clip(lp_accel[0] / 9.81, -1.0, 1.0))
        tilt_roll = -np.arcsin(np.clip(lp_accel[1] / 9.81, -1.0, 1.0))
        
        # --- 4. Tổng hợp ---
        # Góc xuất ra CKAS = Tích phân High-pass Gyro + Tilt Coordination
        yaw_out = hp_gyro[2] * self.dt * self.scale_rot
        pitch_out = (hp_gyro[1] * self.dt + tilt_pitch) * self.scale_rot
        roll_out = (hp_gyro[0] * self.dt + tilt_roll) * self.scale_rot
        
        x_out, y_out, z_out = self.pos * self.scale_trans
        
        return x_out, y_out, z_out, yaw_out, pitch_out, roll_out

def run_udp_washout_process(data_queue, ip, port):
    """
    Tiến trình độc lập xử lý Washout Filter và truyền UDP đến CKAS.
    """
    filter = WashoutFilter(dt=0.05) # Giả định CARLA chạy ở 20 FPS (0.05s) hoặc được đồng bộ hóa
    ckas = CKASController(ip, port)
    
    last_data_time = time.time()
    
    while True:
        try:
            # Lấy dữ liệu với timeout 0.1s
            # data_queue item: (timestamp, accel, gyro)
            t, accel, gyro = data_queue.get(timeout=0.1)
            
            # Xử lý Washout Filter
            x, y, z, yaw, pitch, roll = filter.process(accel, gyro)
            
            # Bắn gói tin UDP real-time
            ckas.send_move(x, y, z, yaw, pitch, roll)
            last_data_time = time.time()
            
        except queue.Empty:
            # Nếu queue rỗng quá 0.5s -> gửi keep-alive
            if time.time() - last_data_time > 0.5:
                ckas.send_keep_alive()
                last_data_time = time.time()
        except KeyboardInterrupt:
            break

    ckas.close()
