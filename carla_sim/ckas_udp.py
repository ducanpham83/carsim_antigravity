import socket
import time

class CKASController:
    def __init__(self, ip: str, port: int):
        self.ip = ip
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        print(f"[CKAS] Khởi tạo kết nối UDP tới {self.ip}:{self.port}")

    def crc8_ccitt(self, data: str) -> str:
        """
        Tính toán CRC-8-CCITT.
        Đa thức: 0xE0 (LSB-first)
        Khởi tạo: 0xFF
        Kết thúc XOR: 0xFF
        """
        crc = 0xFF
        for char in data:
            crc ^= ord(char)
            for _ in range(8):
                if crc & 0x01:
                    crc = (crc >> 1) ^ 0xE0
                else:
                    crc >>= 1
        crc ^= 0xFF
        return f"{crc:02X}"

    def send_move(self, x: float, y: float, z: float, yaw: float, pitch: float, roll: float):
        """
        Format chuỗi lệnh: ~M <x> <y> <z> <yaw> <pitch> <roll>|<crc>\r\n
        Gửi tối đa 4 chữ số thập phân.
        """
        # Thân lệnh bắt đầu từ sau '~' đến trước '|'
        body = f"M {x:.4f} {y:.4f} {z:.4f} {yaw:.4f} {pitch:.4f} {roll:.4f}"
        crc_hex = self.crc8_ccitt(body)
        packet = f"~{body}|{crc_hex}\r\n"
        
        try:
            self.sock.sendto(packet.encode('ascii'), (self.ip, self.port))
        except BlockingIOError:
            pass # Bỏ qua nếu buffer đầy

    def send_keep_alive(self):
        """Gửi lệnh ~\r\n để giữ kết nối."""
        packet = "~\r\n"
        try:
            self.sock.sendto(packet.encode('ascii'), (self.ip, self.port))
        except BlockingIOError:
            pass

    def close(self):
        self.sock.close()
