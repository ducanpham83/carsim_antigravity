import csv
import math
import pygame
import os
import carla

class TrajectoryManager:
    def __init__(self, csv_path=None, carla_world=None, use_astar=True, reverse_dest=False, destinations_list=None):
        self.waypoints = [] # (x, y, RoadOption)
        self.destinations = [] # raw loaded points
        self.current_target_idx = 0
        self.carla_world = carla_world
        self.use_astar = use_astar
        self.reverse_dest = reverse_dest
        self.topology_segments = []
        
        self.extract_topology()
        
        if destinations_list is not None:
            self.destinations = destinations_list
            if self.reverse_dest and len(self.destinations) > 1:
                self.destinations.reverse()
        elif csv_path:
            self.load_csv(csv_path)
        
    def extract_topology(self):
        if not self.carla_world:
            return
        print("[INFO] Đang tải bản đồ Topology để vẽ Minimap...")
        amap = self.carla_world.get_map()
        topology = amap.get_topology()
        # Lưu trữ các đoạn thẳng (Road segments)
        for wp1, wp2 in topology:
            p1 = (wp1.transform.location.x, wp1.transform.location.y)
            p2 = (wp2.transform.location.x, wp2.transform.location.y)
            self.topology_segments.append((p1, p2))
        print(f"[INFO] Tải thành công {len(self.topology_segments)} đoạn đường topology.")

    def load_csv(self, csv_path):
        if not csv_path or not os.path.exists(csv_path):
            print(f"[WARNING] Trajectory CSV file not found or path empty: '{csv_path}'")
            return
            
        destinations = []
        spawn_points = []
        if self.carla_world:
            spawn_points = self.carla_world.get_map().get_spawn_points()
            
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                for row in reader:
                    norm_row = {k.strip().lower(): v for k, v in row.items()}
                    loc = None
                    
                    # 1. Try ID or Spawn Index
                    id_key = next((k for k in ['id', 'spawn index', 'spawn_index'] if k in norm_row), None)
                    if id_key and norm_row[id_key].strip():
                        try:
                            sp_id = int(norm_row[id_key])
                            if sp_id < len(spawn_points):
                                loc = spawn_points[sp_id].location
                        except ValueError:
                            pass
                            
                    # 2. Try X, Y
                    if loc is None:
                        x_key = next((k for k in ['x', 'pos_x', 'transform.location.x'] if k in norm_row), None)
                        y_key = next((k for k in ['y', 'pos_y', 'transform.location.y'] if k in norm_row), None)
                        if x_key and y_key:
                            try:
                                loc = carla.Location(x=float(norm_row[x_key]), y=float(norm_row[y_key]), z=0.0)
                            except ValueError:
                                pass
                                
                    if loc is not None:
                        destinations.append(loc)
        
        if not destinations:
            print(f"[WARNING] Không tìm thấy điểm đến hợp lệ nào trong {csv_path}")
            return
            
        if self.reverse_dest and len(destinations) > 1:
            destinations.reverse()
            
        self.destinations = destinations
        print(f"[INFO] Tải thành công {len(destinations)} mốc (destinations).")

        from agents.navigation.local_planner import RoadOption
        
        if self.use_astar and self.carla_world and len(destinations) > 1:
            try:
                from agents.navigation.global_route_planner import GlobalRoutePlanner
                amap = self.carla_world.get_map()
                grp = GlobalRoutePlanner(amap, 2.0)
                
                print("[INFO] Đang chạy thuật toán A* để sinh quỹ đạo chi tiết...")
                for i in range(len(destinations) - 1):
                    start_loc = destinations[i]
                    end_loc = destinations[i+1]
                    try:
                        route = grp.trace_route(start_loc, end_loc)
                        for wp, option in route:
                            # Avoid duplicates
                            if not self.waypoints or math.hypot(self.waypoints[-1][0] - wp.transform.location.x, self.waypoints[-1][1] - wp.transform.location.y) > 0.5:
                                self.waypoints.append((wp.transform.location.x, wp.transform.location.y, option))
                    except Exception as e:
                        print(f"[WARNING] Không thể tìm đường từ mốc {i} tới {i+1}: {e}")
            except ImportError:
                print("[ERROR] Không thể import agents.navigation.global_route_planner. Hãy đảm bảo CARLA PythonAPI/agents nằm trong PYTHONPATH.")
                self.use_astar = False
                
        if not self.use_astar or len(destinations) <= 1:
            # Load dưới dạng quỹ đạo pre-calculated dày đặc
            for loc in destinations:
                self.waypoints.append((loc.x, loc.y, RoadOption.LANEFOLLOW))
                
        print(f"[INFO] Hoàn tất sinh quỹ đạo với {len(self.waypoints)} waypoints.")

    def get_navigation_warning(self, car_x, car_y, car_yaw):
        if not self.waypoints:
            return "CHƯA LOAD QUỸ ĐẠO (CSV)", 0.0
            
        if self.current_target_idx >= len(self.waypoints):
            return "ĐIỂM ĐẾN ĐÃ ĐẠT", 0.0

        target_x, target_y, _ = self.waypoints[self.current_target_idx]
        dist_to_target = math.hypot(target_x - car_x, target_y - car_y)

        if dist_to_target < 5.0: # Next target
            self.current_target_idx += 1
            if self.current_target_idx >= len(self.waypoints):
                return "HOÀN THÀNH", 0.0

        # Cảnh báo sớm bằng cách Look-ahead (nhìn về phía trước 50m)
        warning = "ĐI THẲNG"
        dist_to_turn = dist_to_target
        accumulated_dist = 0.0
        prev_x, prev_y = car_x, car_y
        
        try:
            from agents.navigation.local_planner import RoadOption
            
            for i in range(self.current_target_idx, min(self.current_target_idx + 50, len(self.waypoints))):
                wx, wy, option = self.waypoints[i]
                accumulated_dist += math.hypot(wx - prev_x, wy - prev_y)
                prev_x, prev_y = wx, wy
                
                if accumulated_dist > 50.0:
                    break
                    
                if option in [RoadOption.LEFT, RoadOption.RIGHT]:
                    warning = "RẼ TRÁI" if option == RoadOption.LEFT else "RẼ PHẢI"
                    dist_to_turn = accumulated_dist
                    break
        except ImportError:
            pass # Fallback

        return warning, dist_to_turn

    def draw_minimap(self, surface, car_x, car_y, car_yaw, minimap_surface=None):
        # Set clip rectangle to avoid bleeding
        map_rect = pygame.Rect(surface.get_width() - 220, 20, 200, 200)
        surface.set_clip(map_rect)

        # Background
        if minimap_surface:
            # Scale or blit semantic image. The semantic image is 200x200
            # It's centered around the car, but its orientation might need to be aligned
            # Usually, the top-down camera is fixed to the car's rotation.
            # So the map itself is rotated. Wait, if the minimap_surface is rotated with the car,
            # we don't rotate the waypoints! The waypoints are relative to the car.
            # Yes, our waypoint drawing logic below rotates the waypoints by -car_yaw.
            # This perfectly matches the top-down camera which is attached to the car!
            surface.blit(minimap_surface, (map_rect.x, map_rect.y))
            pygame.draw.rect(surface, (255, 255, 255), map_rect, 2)
        else:
            pygame.draw.rect(surface, (30, 30, 30), map_rect)
            pygame.draw.rect(surface, (255, 255, 255), map_rect, 2)

        center_x, center_y = map_rect.center
        scale = 2.5 # Semantic camera FOV 90, Z=40 -> 80m width -> 200/80 = 2.5
        rad = math.radians(-car_yaw - 90)
        cos_rad = math.cos(rad)
        sin_rad = math.sin(rad)

        # 2. Vẽ Quỹ đạo (Trajectory)
        if self.waypoints:
            points_to_draw = []
            for wx, wy, _ in self.waypoints:
                dx = wx - car_x
                dy = wy - car_y
                
                if max(abs(dx), abs(dy)) > 60:
                    continue
                
                rot_x = dx * cos_rad - dy * sin_rad
                rot_y = dx * sin_rad + dy * cos_rad

                px = center_x + rot_x * scale
                py = center_y + rot_y * scale

                # Không cần kiểm tra collidepoint vì đã có set_clip
                points_to_draw.append((px, py))

            if len(points_to_draw) >= 2:
                pygame.draw.lines(surface, (0, 255, 0), False, points_to_draw, 3)

        # 3. Vẽ xe (Marker tam giác đỏ ở tâm)
        pygame.draw.polygon(surface, (255, 0, 0), [
            (center_x, center_y - 10),
            (center_x - 5, center_y + 5),
            (center_x + 5, center_y + 5)
        ])
        
        # Reset clip
        surface.set_clip(None)
