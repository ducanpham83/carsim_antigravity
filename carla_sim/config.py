import json
import os

SETTINGS_FILE = "settings.json"

class Config:
    def __init__(self, file_path=SETTINGS_FILE):
        self.file_path = file_path
        self.config_data = {}
        self.load()

    def load(self):
        if os.path.exists(self.file_path):
            with open(self.file_path, "r", encoding="utf-8") as f:
                self.config_data = json.load(f)
        else:
            print(f"[WARNING] Settings file {self.file_path} not found. Using defaults.")
            self.config_data = self.get_defaults()
            self.save()

    def save(self):
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump(self.config_data, f, indent=4)

    def get_defaults(self):
        return {
            "carla": {
                "host": "127.0.0.1",
                "port": 2000,
                "map": "Town01",
                "resolution_width": 1280,
                "resolution_height": 720,
                "fullscreen": False
            },
            "ckas": {
                "ip": "192.168.1.100",
                "port": 4000,
                "enabled": True
            },
            "joystick": {
                "steer_idx": 0,
                "throttle_idx": 1,
                "brake_idx": 2,
                "clutch_idx": 3,
                "handbrake_btn": 4,
                "reverse_btn": 5,
                "steer_sensitivity": 1.0,
                "sensitivity_increase_btn": 19,
                "sensitivity_decrease_btn": 20
            },
            "trajectory": {
                "csv_path": "trajectories/sample_trajectory.csv",
                "enabled": True
            }
        }

    def get(self, section, key, default=None):
        return self.config_data.get(section, {}).get(key, default)

    def set(self, section, key, value):
        if section not in self.config_data:
            self.config_data[section] = {}
        self.config_data[section][key] = value

global_config = Config()
