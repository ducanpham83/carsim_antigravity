import tkinter as tk
from tkinter import ttk, filedialog
import json
import subprocess
import os
import sys
from config import global_config

class SimulationLauncher:
    def __init__(self, root):
        self.root = root
        self.root.title("CARLA 3D Simulator Launcher")
        self.root.geometry("500x600")
        
        # --- CARLA Settings ---
        frame_carla = tk.LabelFrame(self.root, text="CARLA Settings", padx=10, pady=10)
        frame_carla.pack(fill="x", padx=10, pady=5)
        
        tk.Label(frame_carla, text="Map:").grid(row=0, column=0, sticky="w")
        self.map_var = tk.StringVar(value=global_config.get('carla', 'map', 'Town01'))
        self.map_entry = tk.Entry(frame_carla, textvariable=self.map_var)
        self.map_entry.grid(row=0, column=1, sticky="ew")
        
        tk.Label(frame_carla, text="Resolution:").grid(row=1, column=0, sticky="w")
        self.res_var = tk.StringVar(value=f"{global_config.get('carla', 'resolution_width', 1280)}x{global_config.get('carla', 'resolution_height', 720)}")
        self.res_entry = tk.Entry(frame_carla, textvariable=self.res_var)
        self.res_entry.grid(row=1, column=1, sticky="ew")

        # --- Trajectory Settings ---
        frame_traj = tk.LabelFrame(self.root, text="Trajectory Settings", padx=10, pady=10)
        frame_traj.pack(fill="x", padx=10, pady=5)
        
        self.traj_enable_var = tk.BooleanVar(value=global_config.get('trajectory', 'enabled', True))
        tk.Checkbutton(frame_traj, text="Enable Trajectory Navigation", variable=self.traj_enable_var).grid(row=0, column=0, columnspan=2, sticky="w")

        self.astar_enable_var = tk.BooleanVar(value=global_config.get('trajectory', 'use_astar', True))
        tk.Checkbutton(frame_traj, text="Use A* Routing (Connect points automatically)", variable=self.astar_enable_var).grid(row=1, column=0, columnspan=2, sticky="w")
        
        self.reverse_enable_var = tk.BooleanVar(value=global_config.get('trajectory', 'reverse_dest', False))
        tk.Checkbutton(frame_traj, text="Reverse CSV Points", variable=self.reverse_enable_var).grid(row=2, column=0, columnspan=2, sticky="w")
        
        tk.Label(frame_traj, text="CSV Path:").grid(row=3, column=0, sticky="w")
        self.csv_var = tk.StringVar(value=global_config.get('trajectory', 'csv_path', ''))
        self.csv_entry = tk.Entry(frame_traj, textvariable=self.csv_var, width=30)
        self.csv_entry.grid(row=3, column=1, sticky="ew")
        tk.Button(frame_traj, text="Browse", command=self.browse_csv).grid(row=3, column=2, padx=5)
        tk.Button(frame_traj, text="Preview", command=self.preview_trajectory, bg="orange").grid(row=3, column=3, padx=5)

        # --- CKAS Settings ---
        frame_ckas = tk.LabelFrame(self.root, text="CKAS UDP Settings", padx=10, pady=10)
        frame_ckas.pack(fill="x", padx=10, pady=5)
        
        self.ckas_enable_var = tk.BooleanVar(value=global_config.get('ckas', 'enabled', True))
        tk.Checkbutton(frame_ckas, text="Enable CKAS UDP Output", variable=self.ckas_enable_var).grid(row=0, column=0, columnspan=2, sticky="w")
        
        tk.Label(frame_ckas, text="IP Address:").grid(row=1, column=0, sticky="w")
        self.ip_var = tk.StringVar(value=global_config.get('ckas', 'ip', '192.168.1.100'))
        tk.Entry(frame_ckas, textvariable=self.ip_var).grid(row=1, column=1, sticky="ew")
        
        tk.Label(frame_ckas, text="Port:").grid(row=2, column=0, sticky="w")
        self.port_var = tk.IntVar(value=global_config.get('ckas', 'port', 4000))
        tk.Entry(frame_ckas, textvariable=self.port_var).grid(row=2, column=1, sticky="ew")

        # --- Waypoint Editor ---
        frame_wp = tk.LabelFrame(self.root, text="Waypoint Editor (Loaded from CSV)", padx=10, pady=5)
        frame_wp.pack(fill="both", expand=True, padx=10, pady=5)
        
        seq_frame = tk.Frame(frame_wp)
        seq_frame.pack(fill="x", pady=(0, 5))
        tk.Label(seq_frame, text="Sequence (IDs):").pack(side="left")
        self.seq_var = tk.StringVar()
        self.seq_entry = tk.Entry(seq_frame, textvariable=self.seq_var)
        self.seq_entry.pack(side="left", fill="x", expand=True, padx=5)
        tk.Button(seq_frame, text="Apply", command=self.apply_sequence).pack(side="right")
        
        self.wp_listbox = tk.Listbox(frame_wp, selectmode=tk.SINGLE, height=8)
        self.wp_listbox.pack(side="left", fill="both", expand=True)
        
        scrollbar = tk.Scrollbar(frame_wp)
        scrollbar.pack(side="left", fill="y")
        self.wp_listbox.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.wp_listbox.yview)
        
        wp_btn_frame = tk.Frame(frame_wp)
        wp_btn_frame.pack(side="right", fill="y", padx=5)
        tk.Button(wp_btn_frame, text="Up", command=self.wp_move_up, width=8).pack(pady=2)
        tk.Button(wp_btn_frame, text="Down", command=self.wp_move_down, width=8).pack(pady=2)
        tk.Button(wp_btn_frame, text="Delete", command=self.wp_delete, width=8).pack(pady=2)

        # --- Actions ---
        btn_frame = tk.Frame(self.root, pady=20)
        btn_frame.pack(fill="x", padx=10)
        
        tk.Button(btn_frame, text="Save Configurations", command=self.save_config, width=20).pack(side="left", padx=5)
        tk.Button(btn_frame, text="Start Simulation", command=self.start_sim, width=20, bg="green", fg="white").pack(side="right", padx=5)

        self.csv_data = []
        self.csv_headers = []
        if self.csv_var.get():
            self.load_csv_to_listbox(self.csv_var.get())

    def load_csv_to_listbox(self, filename):
        import csv
        self.wp_listbox.delete(0, tk.END)
        self.csv_data = []
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames: return
                self.csv_headers = reader.fieldnames
                for row in reader:
                    self.csv_data.append(row)
                    norm_row = {k.strip().lower(): v for k, v in row.items()}
                    id_key = next((k for k in ['id', 'spawn index', 'spawn_index'] if k in norm_row), None)
                    if id_key and norm_row[id_key].strip():
                        display = f"Spawn Point ID: {norm_row[id_key].strip()}"
                    elif 'x' in norm_row and 'y' in norm_row:
                        display = f"X: {norm_row['x']}, Y: {norm_row['y']}"
                    elif 'transform.location.x' in norm_row:
                        display = f"X: {norm_row['transform.location.x']}, Y: {norm_row['transform.location.y']}"
                    else:
                        display = str(row)
                    self.wp_listbox.insert(tk.END, display)
            self.update_sequence_view()
        except Exception as e:
            print(f"[ERROR] Cannot load CSV to editor: {e}")

    def update_sequence_view(self):
        ids = []
        for row in self.csv_data:
            norm_row = {k.strip().lower(): v for k, v in row.items()}
            id_key = next((k for k in ['id', 'spawn index', 'spawn_index'] if k in norm_row), None)
            if id_key and norm_row[id_key].strip():
                ids.append(norm_row[id_key].strip())
        if ids:
            self.seq_var.set(", ".join(ids))

    def apply_sequence(self):
        seq = self.seq_var.get().strip()
        if not seq: return
        ids = [x.strip() for x in seq.split(',') if x.strip()]
        
        new_data = []
        for sp_id in ids:
            found = False
            for row in self.csv_data:
                norm_row = {k.strip().lower(): v for k, v in row.items()}
                id_key = next((k for k in ['id', 'spawn index', 'spawn_index'] if k in norm_row), None)
                if id_key and norm_row[id_key].strip() == sp_id:
                    new_data.append(row)
                    found = True
                    break
            if not found:
                new_data.append({'id': sp_id})
                if 'id' not in self.csv_headers:
                    self.csv_headers.append('id')
                    
        self.csv_data = new_data
        self.wp_listbox.delete(0, tk.END)
        for row in self.csv_data:
            norm_row = {k.strip().lower(): v for k, v in row.items()}
            id_key = next((k for k in ['id', 'spawn index', 'spawn_index'] if k in norm_row), None)
            if id_key and norm_row[id_key].strip():
                display = f"Spawn Point ID: {norm_row[id_key].strip()}"
            elif 'x' in norm_row and 'y' in norm_row:
                display = f"X: {norm_row['x']}, Y: {norm_row['y']}"
            elif 'transform.location.x' in norm_row:
                display = f"X: {norm_row['transform.location.x']}, Y: {norm_row['transform.location.y']}"
            else:
                display = str(row)
            self.wp_listbox.insert(tk.END, display)

    def wp_move_up(self):
        selection = self.wp_listbox.curselection()
        if not selection: return
        idx = selection[0]
        if idx == 0: return
        
        text = self.wp_listbox.get(idx)
        self.wp_listbox.delete(idx)
        self.wp_listbox.insert(idx - 1, text)
        
        self.csv_data[idx], self.csv_data[idx - 1] = self.csv_data[idx - 1], self.csv_data[idx]
        self.wp_listbox.selection_set(idx - 1)
        self.update_sequence_view()
        
    def wp_move_down(self):
        selection = self.wp_listbox.curselection()
        if not selection: return
        idx = selection[0]
        if idx == self.wp_listbox.size() - 1: return
        
        text = self.wp_listbox.get(idx)
        self.wp_listbox.delete(idx)
        self.wp_listbox.insert(idx + 1, text)
        
        self.csv_data[idx], self.csv_data[idx + 1] = self.csv_data[idx + 1], self.csv_data[idx]
        self.wp_listbox.selection_set(idx + 1)
        self.update_sequence_view()
        
    def wp_delete(self):
        selection = self.wp_listbox.curselection()
        if not selection: return
        idx = selection[0]
        self.wp_listbox.delete(idx)
        del self.csv_data[idx]
        if idx < self.wp_listbox.size():
            self.wp_listbox.selection_set(idx)
        elif self.wp_listbox.size() > 0:
            self.wp_listbox.selection_set(idx - 1)
        self.update_sequence_view()

    def get_effective_csv_path(self):
        if not hasattr(self, 'csv_data') or not self.csv_data:
            return self.csv_var.get()
            
        import csv
        out_path = "_edited_trajectory.csv"
        try:
            with open(out_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=self.csv_headers)
                writer.writeheader()
                writer.writerows(self.csv_data)
            return os.path.abspath(out_path)
        except Exception as e:
            print(f"[ERROR] Failed to save edited CSV: {e}")
            return self.csv_var.get()

    def browse_csv(self):
        filename = filedialog.askopenfilename(title="Select Trajectory CSV", filetypes=[("CSV Files", "*.csv")])
        if filename:
            self.csv_var.set(filename)
            self.load_csv_to_listbox(filename)

    def save_config(self):
        try:
            w, h = self.res_var.get().split('x')
            global_config.set('carla', 'resolution_width', int(w))
            global_config.set('carla', 'resolution_height', int(h))
        except ValueError:
            print("[ERROR] Invalid resolution format. Use WxH.")
            
        global_config.set('carla', 'map', self.map_var.get())
        global_config.set('trajectory', 'enabled', self.traj_enable_var.get())
        global_config.set('trajectory', 'use_astar', self.astar_enable_var.get())
        global_config.set('trajectory', 'reverse_dest', self.reverse_enable_var.get())
        global_config.set('trajectory', 'csv_path', self.get_effective_csv_path())
        global_config.set('ckas', 'enabled', self.ckas_enable_var.get())
        global_config.set('ckas', 'ip', self.ip_var.get())
        global_config.set('ckas', 'port', self.port_var.get())
        
        global_config.save()
        print("[INFO] Settings saved successfully.")

    def start_sim(self):
        self.save_config()
        print("[INFO] Starting CARLA simulation...")
        script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manual_control_full.py")
        subprocess.Popen([sys.executable, script_path])

    def preview_trajectory(self):
        import matplotlib.pyplot as plt
        import carla
        import sys
        import numpy as np
        import queue
        from trajectory_manager import TrajectoryManager
        
        try:
            client = carla.Client(global_config.get('carla', 'host', '127.0.0.1'), 2000)
            client.set_timeout(20.0)
            target_map = self.map_var.get()
            
            print(f"[INFO] Đang kết nối tới CARLA để tải map {target_map}...")
            world = client.get_world()
            if world.get_map().name.split('/')[-1] != target_map:
                world = client.load_world(target_map)
                
            amap = world.get_map()
            
            use_astar = self.astar_enable_var.get()
            reverse_dest = self.reverse_enable_var.get()
            csv_path = self.get_effective_csv_path()
            traj_manager = TrajectoryManager(csv_path, carla_world=world, use_astar=use_astar, reverse_dest=reverse_dest)
            
            plt.figure(figsize=(12, 12))
            plt.title(f"Trajectory Preview (2D Polygon) - {target_map}")
            
            import math
            print("[INFO] Đang dựng bản đồ Topology 2D Polygon...")
            topology = amap.get_topology()
            for wp1, wp2 in topology:
                dx = wp2.transform.location.x - wp1.transform.location.x
                dy = wp2.transform.location.y - wp1.transform.location.y
                length = math.hypot(dx, dy)
                if length == 0: continue
                
                nx = -dy / length
                ny = dx / length
                half_width = wp1.lane_width / 2.0
                
                p1x = wp1.transform.location.x + nx * half_width
                p1y = wp1.transform.location.y + ny * half_width
                p2x = wp1.transform.location.x - nx * half_width
                p2y = wp1.transform.location.y - ny * half_width
                p3x = wp2.transform.location.x - nx * half_width
                p3y = wp2.transform.location.y - ny * half_width
                p4x = wp2.transform.location.x + nx * half_width
                p4y = wp2.transform.location.y + ny * half_width
                
                plt.fill([p1x, p2x, p3x, p4x], [p1y, p2y, p3y, p4y], color='lightgray')

            # --- MỚI: Vẽ tất cả các Spawn Points có trên bản đồ kèm Index ---
            spawn_points = amap.get_spawn_points()
            for idx, sp in enumerate(spawn_points):
                plt.scatter(sp.location.x, sp.location.y, color='cyan', s=15, zorder=7)
                plt.text(sp.location.x, sp.location.y, str(idx), color='darkblue', fontsize=7, ha='center', va='bottom', zorder=8)

            # --- 2. Vẽ dãy điểm Destination (Checkpoints) trong Quỹ đạo ---
            if hasattr(traj_manager, 'destinations') and traj_manager.destinations:
                pts_to_draw = []
                # Nếu không dùng A* và danh sách nạp vào quá dài (dense waypoints), chỉ vẽ điểm đầu và điểm cuối
                if not use_astar and len(traj_manager.destinations) > 20:
                    pts_to_draw = [(0, traj_manager.destinations[0]), (len(traj_manager.destinations)-1, traj_manager.destinations[-1])]
                else:
                    pts_to_draw = enumerate(traj_manager.destinations)
                    
                for i, loc in pts_to_draw:
                    color = 'green' if i == 0 else ('blue' if i == len(traj_manager.destinations)-1 else 'yellow')
                    plt.scatter(loc.x, loc.y, color=color, s=200, edgecolors='black', zorder=9)
                    
                    # Tìm ID thật sự của điểm này (nếu trùng với spawn point)
                    closest_id = str(i + 1) # Default là số thứ tự
                    for sp_idx, sp in enumerate(spawn_points):
                        if loc.distance(sp.location) < 1.0:
                            closest_id = str(sp_idx)
                            break
                    
                    plt.text(loc.x, loc.y, closest_id, color='white' if color in ['blue', 'green'] else 'black', fontsize=9, fontweight='bold', ha='center', va='center', zorder=10)

            # --- 3. Vẽ Quỹ đạo ---
            if traj_manager.waypoints:
                tx = [wp[0] for wp in traj_manager.waypoints]
                ty = [wp[1] for wp in traj_manager.waypoints]
                plt.plot(tx, ty, color='red', linewidth=2, label='A* Trajectory' if use_astar else 'Loaded Waypoints', zorder=6)
                plt.legend()
                
            plt.xlabel('X (m)')
            plt.ylabel('Y (m)')
            plt.gca().invert_yaxis()
            plt.axis('equal')
            plt.grid(True, linestyle='--', alpha=0.5)
            plt.show()
            
        except Exception as e:
            print(f"[ERROR] Quá trình Preview thất bại: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = SimulationLauncher(root)
    root.mainloop()
