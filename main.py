#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# pyright: reportOptionalMemberAccess=false
# pyright: reportOptionalOperand=false
"""CARLA NOA - Main Entry Point
Integrates Perception, Planning, Control, Scenario into a single 0.05s synchronous loop.
Supports manual steering (WASD) and full NOA autopilot mode toggled with P key.
"""

import sys
import os
import glob
import time
import math
import csv
import random
import yaml
from datetime import datetime
import pygame

# Add project root so both 'agents' and 'carla_noa' submodules are importable
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)

try:
    egg_path = glob.glob(os.path.join(_project_root, 'carla', 'dist', 'carla-*%d.%d-%s.egg') % (
        sys.version_info.major, sys.version_info.minor, 'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0]
    sys.path.insert(0, egg_path)
except IndexError:
    pass

# Add CARLA PythonAPI path for agents module
_carla_pythonapi = os.path.join(
    os.environ.get('CARLA_ROOT', r'F:\Carla_0.9.15\WindowsNoEditor'),
    'PythonAPI', 'carla')
if os.path.isdir(_carla_pythonapi) and _carla_pythonapi not in sys.path:
    sys.path.insert(0, _carla_pythonapi)

# Force the local directory to the absolute front of sys.path
# so that the local 'agents' folder overrides the official CARLA one.
_local_noa_dir = os.path.dirname(os.path.abspath(__file__))
if _local_noa_dir in sys.path:
    sys.path.remove(_local_noa_dir)
sys.path.insert(0, _local_noa_dir)

import carla
import numpy as np
import pygame

# CARLA agents utilities (from PythonAPI)
from agents.navigation.controller import VehiclePIDController
from agents.tools.misc import distance_vehicle, draw_waypoints, is_within_distance

# Import our subsystems
from perception.detector import ObjectDetector
from perception.radar_fusion import RadarFusion
from perception.traffic_light import TrafficLightDetector
from perception.predictor import BehaviorPredictor
from planning.global_planner import GlobalPlanner
from planning.local_planner import FrenetPlanner
from control.longitudinal import LongitudinalController
from control.supervisor import OvertakingSupervisor, SystemSupervisor
from control.lateral import LateralController
from scenario.weather_manager import WeatherManager
from scenario.npc_manager import NPCManager
from gui.dashboard import Dashboard
from utils.coordinate import get_speed, waypoints_to_ref_path
from utils.logger import SystemLogger, CSVRecorder


# ---------------------------------------------------------------------------
# Camera callback helper (convert CARLA image to pygame surface)
# ---------------------------------------------------------------------------
def pygame_callback(data, obj):
    img = np.frombuffer(data.raw_data, dtype=np.uint8).reshape((data.height, data.width, 4))
    img = img[:, :, :3]
    img = img[:, :, ::-1]  # 将 BGR 通道反转为正常的 RGB 颜色
    obj.surface = pygame.surfarray.make_surface(img.swapaxes(0, 1))
    if getattr(obj, 'dashboard', None) is not None:
        obj.dashboard.sensor_surface = obj.surface


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------
def load_config(path=None):
    if path is None:
        # Search from multiple locations (script dir, project root, cwd)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        candidates = [
            os.path.join(script_dir, 'config.yaml'),
            os.path.join(project_root, 'carla_noa', 'config.yaml'),
            os.path.join(project_root, 'config.yaml'),
            os.path.join(os.getcwd(), 'config.yaml'),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                path = candidate
                break
    if path is None:
        raise FileNotFoundError("config.yaml not found")
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Collision listener
# ---------------------------------------------------------------------------
class CollisionListener:
    def __init__(self, sensor, vehicle=None):
        self.collision_detected = False
        self._sensor = sensor
        self._vehicle = vehicle
        self._sensor.listen(self._on_collision)

    def _on_collision(self, event):
        if self._vehicle is not None and getattr(event, 'other_actor', None) == self._vehicle:
            return
        self.collision_detected = True

    @property
    def active(self):
        return self.collision_detected


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
class CARLANOAApp:
    MODE_STANDBY = "STANDBY"
    MODE_NOA = "NOA"
    MODE_MANUAL = "MANUAL"

    def __init__(self, config=None):
        self.config = config or load_config()
        self.logger = SystemLogger(self.config.get('logging', {}))

        carla_cfg = self.config['carla']
        self.client = carla.Client(carla_cfg['host'], carla_cfg['port'])
        self.client.set_timeout(carla_cfg['timeout'])
        self.world = None
        self.ego = None
        self.sensor_callbacks = {}
        self.original_settings = None

        # Dashboards / HUD
        self.dashboard = None
        self.camera_obj = None  # holds pygame Surface

        # Subsystems
        self.detector = None
        self.fusion: RadarFusion = None
        self.light_detector = None
        self.planner = None
        self.local_planner = None
        self.long_ctrl = None
        self.lateral_ctrl = None
        self.weather_mgr = None
        self.npc_mgr = None

        manual_reverse_cfg = self.config.get('control', {}).get('manual_reverse', {})
        self.manual_reverse_brake_speed_ms = manual_reverse_cfg.get('brake_before_reverse_kmh', 1.0) / 3.6
        self.manual_reverse_speed_limit_ms = manual_reverse_cfg.get('reverse_speed_limit_kmh', 20.0) / 3.6
        self.manual_reverse_throttle = manual_reverse_cfg.get('throttle', 1.0)
        self.manual_reverse_brake = manual_reverse_cfg.get('brake', 0.3)
        self.manual_reverse_throttle_ramp = manual_reverse_cfg.get('throttle_ramp_per_tick', 0.08)
        self.manual_reverse_brake_ramp = manual_reverse_cfg.get('brake_ramp_per_tick', 0.12)

        # State
        self.mode = self.MODE_STANDBY
        self.current_weather = 'sunny'
        self.running = True
        self.collision_listener = None
        self.manual_control = None  # dict last manual command
        self.frame_count = 0
        self.start_time = 0.0
        self.global_waypoints = []
        self.wp_index = 0  # current waypoint tracking index (rabbit3 pattern)
        self.goal_location = None
        self.recorder = None
        self._prev_keys = None
        self.pid_controller = None  # CARLA VehiclePIDController (optional)

        # Manual control state
        self.manual_throttle = 0.0
        self.manual_brake = 0.0
        self.manual_steer = 0.0
        self.manual_reverse_throttle_state = 0.0
        self.manual_reverse_brake_state = 0.0
        self.last_lane_change_time = 0.0
        self.lane_change_request_dir = None
        self.lane_change_request_ticks = 0
        

        # Birdseye view settings
        self.birdseye_enabled = False  # Disable by default
       
        self.last_path_draw_time = 0.0  # Timestamp of last path drawing
        self.path_refresh_interval = self.config.get('gui', {}).get('path_refresh_interval', 10.0)  # Refresh path every 10 seconds

    def connect(self):
        """Connect to CARLA server and prepare world."""
        self.logger.info(f"Connecting to {self.config['carla']['host']}:{self.config['carla']['port']}")
        try:
            self.world = self.client.get_world()
            
            # Load specific map if configured
            target_map = self.config.get('carla', {}).get('map', None)
            if target_map:
                current_map = self.world.get_map().name.split('/')[-1]
                if current_map != target_map:
                    self.logger.info(f"Loading configured map: {target_map} (was {current_map})")
                    self.world = self.client.load_world(target_map)
                    
            self.logger.info(f"Connected! Current map: {self.world.get_map().name}")
        except RuntimeError as e:
            self.logger.error(f"Failed to connect to CARLA: {e}")
            self.logger.error("Make sure the CARLA Server (CarlaUE4.exe) is running.")
            sys.exit(1)

    def init_pygame(self):
        """Initialize PyGame dashboard."""
        gui_cfg = self.config.get('gui', {})
        self.dashboard = Dashboard(gui_cfg)
        pygame.init()
        self.camera_obj = type('CameraObj', (), {'surface': None})()
        self.camera_obj.dashboard = self.dashboard

    def setup_carla(self):
        """Set up synchronous mode, ego vehicle, sensors."""
        carla_cfg = self.config['carla']
        self.setup_synchronous(carla_cfg)
        self.spawn_ego()
        self.attach_sensors()
        self.world.tick()  # one tick for sensor init

    def setup_synchronous(self, cfg):
        # 优化：在修改前，先克隆一份最原始的服务器设置
        self.original_settings = self.world.get_settings()

        settings = self.world.get_settings()
        settings.synchronous_mode = cfg.get('synchronous_mode', True)
        settings.fixed_delta_seconds = cfg.get('fixed_delta_seconds', 0.05)
        if cfg.get('substepping', False):
            settings.substepping = True
            settings.max_substep_delta_time = cfg.get('max_substep_delta_time', 0.01)
            settings.max_substeps = cfg.get('max_substeps', 10)
        self.world.apply_settings(settings)
        self.original_settings = settings

    def spawn_ego(self):
        bp_lib = self.world.get_blueprint_library()
        bp = bp_lib.find('vehicle.tesla.model3')
        bp.set_attribute('role_name', 'hero')
        spawn_points = self.world.get_map().get_spawn_points()
        random.shuffle(spawn_points)
        for sp in spawn_points:
            self.ego = self.world.try_spawn_actor(bp, sp)
            if self.ego:
                break
        if self.ego is None:
            self.logger.error("Could not spawn ego vehicle!")
            sys.exit(1)
        
        # 提升测试车刹车性能和轮胎摩擦力，防止打滑和刹不住
        try:
            physics_control = self.ego.get_physics_control()
            for wheel in physics_control.wheels:
                # 增加轮胎抓地力
                wheel.tire_friction = wheel.tire_friction * 4.0
                # 大幅提升最大刹车力矩
                wheel.max_brake_torque = wheel.max_brake_torque * 4.0
            self.ego.apply_physics_control(physics_control)
            self.logger.info("Ego vehicle braking physics enhanced.")
        except Exception as e:
            self.logger.warning(f"Could not enhance braking physics: {e}")

        self.logger.info(f"Ego spawned at ({self.ego.get_location().x:.1f}, {self.ego.get_location().y:.1f})")

    def attach_sensors(self):
        bp_lib = self.world.get_blueprint_library()

        # RGB Camera
        cam_bp = bp_lib.find('sensor.camera.rgb')
        s_cfg = self.config.get('sensors', {}).get('camera_rgb', {})
        cam_bp.set_attribute('image_size_x', str(s_cfg.get('image_size_x', 800)))
        cam_bp.set_attribute('image_size_y', str(s_cfg.get('image_size_y', 600)))
        cam_bp.set_attribute('fov', str(s_cfg.get('fov', 90)))
        loc = s_cfg.get('location', {})
        rot = s_cfg.get('rotation', {})
        rotation = carla.Rotation(
            pitch=rot.get('pitch', 0.0),
            yaw=rot.get('yaw', 0.0),
            roll=rot.get('roll', 0.0))
        trans = carla.Transform(
            carla.Location(
                x=loc.get('x', 1.6),
                y=loc.get('y', 0.0),
                z=loc.get('z', 1.7)),
            rotation)
        self.camera = self.world.spawn_actor(cam_bp, trans, attach_to=self.ego)

        # Radar (front)
        radar_bp = bp_lib.find('sensor.other.radar')
        r_cfg = self.config.get('sensors', {}).get('radar', {})
        radar_bp.set_attribute('horizontal_fov', str(r_cfg.get('horizontal_fov', 30)))
        radar_bp.set_attribute('vertical_fov', str(r_cfg.get('vertical_fov', 30)))
        radar_bp.set_attribute('points_per_second', str(r_cfg.get('points_per_second', 1500)))
        radar_loc = r_cfg.get('location', {})
        radar_trans = carla.Transform(carla.Location(
            x=radar_loc.get('x', 2.0),
            y=radar_loc.get('y', 0.0),
            z=radar_loc.get('z', 1.0)))
        self.radar = self.world.spawn_actor(radar_bp, radar_trans, attach_to=self.ego)

        # Side radar (left)
        side_radar_bp = bp_lib.find('sensor.other.radar')
        side_r_cfg = self.config.get('sensors', {}).get('side_radar', {})
        side_radar_bp.set_attribute('horizontal_fov', str(side_r_cfg.get('horizontal_fov', 120)))
        side_radar_bp.set_attribute('vertical_fov', str(side_r_cfg.get('vertical_fov', 15)))
        side_radar_bp.set_attribute('points_per_second', str(side_r_cfg.get('points_per_second', 1000)))
        left_radar_trans = carla.Transform(
            carla.Location(x=0.0, y=-1.2, z=1.0),
            carla.Rotation(yaw=-90.0))  # 朝向左侧
        self.side_radar_left = self.world.spawn_actor(side_radar_bp, left_radar_trans, attach_to=self.ego)

        # Side radar (right)
        right_radar_trans = carla.Transform(
            carla.Location(x=0.0, y=1.2, z=1.0),
            carla.Rotation(yaw=90.0))  # 朝向右側
        self.side_radar_right = self.world.spawn_actor(side_radar_bp, right_radar_trans, attach_to=self.ego)

        # Front side radar (left)
        front_left_radar_trans = carla.Transform(
            carla.Location(x=2.2, y=-1.0, z=1.0),
            carla.Rotation(yaw=-45.0))
        self.radar_front_left = self.world.spawn_actor(side_radar_bp, front_left_radar_trans, attach_to=self.ego)

        # Front side radar (right)
        front_right_radar_trans = carla.Transform(
            carla.Location(x=2.2, y=1.0, z=1.0),
            carla.Rotation(yaw=45.0))
        self.radar_front_right = self.world.spawn_actor(side_radar_bp, front_right_radar_trans, attach_to=self.ego)

        # Rear radar
        rear_radar_trans = carla.Transform(
            carla.Location(x=-2.4, y=0.0, z=1.0),
            carla.Rotation(yaw=180.0))  # 朝向正后方
        self.radar_rear = self.world.spawn_actor(side_radar_bp, rear_radar_trans, attach_to=self.ego)

        # Collision sensor
        col_bp = bp_lib.find('sensor.other.collision')
        self.col_sensor = self.world.spawn_actor(col_bp, carla.Transform(), attach_to=self.ego)
        self.collision_listener = CollisionListener(self.col_sensor, self.ego)

        # Setup camera callbacks
        self.camera.listen(lambda image: pygame_callback(image, self.camera_obj))
        self.radar.listen(self._on_radar)
        self.side_radar_left.listen(self._on_side_radar_left)
        self.side_radar_right.listen(self._on_side_radar_right)
        self.radar_front_left.listen(self._on_radar_front_left)
        self.radar_front_right.listen(self._on_radar_front_right)
        self.radar_rear.listen(self._on_radar_rear)

    def _get_signed_longitudinal_speed_ms(self):
        vel = self.ego.get_velocity()
        forward = self.ego.get_transform().get_forward_vector()
        return vel.x * forward.x + vel.y * forward.y + vel.z * forward.z

    def _step_towards(self, current, target, step_up, step_down=None):
        step_down = step_up if step_down is None else step_down
        if target > current:
            return min(target, current + step_up)
        return max(target, current - step_down)

    def _compute_obstacle_nudge(self, ego_loc, ego_yaw_rad, ego_speed_ms, fused_detections):
        """Compute a small steering offset to nudge around near-lane-edge obstacles (parked cars, etc)."""
        if not fused_detections:
            return 0.0
            
        # 1. 提取检测到的所有障碍物的全局坐标 (x, y)
        obs_array = np.array([[obs.get('x', 0.0), obs.get('y', 0.0)] for obs in fused_detections])
        
        # 2. 向量化计算相对距离 dx, dy
        dx = obs_array[:, 0] - ego_loc.x
        dy = obs_array[:, 1] - ego_loc.y
        
        # 3. 向量化旋转矩阵转换到自车坐标系
        cos_yaw = math.cos(ego_yaw_rad)
        sin_yaw = math.sin(ego_yaw_rad)
        x_local = dx * cos_yaw + dy * sin_yaw
        y_local = -dx * sin_yaw + dy * cos_yaw
        
        # 4. 向量化条件过滤: 纵向 2~18m, 横向 0.8~3.2m
        abs_y = np.abs(y_local)
        valid_mask = (x_local > 2.0) & (x_local <= 18.0) & (abs_y >= 0.8) & (abs_y <= 3.2)
        
        if not np.any(valid_mask):
            return 0.0
            
        # 仅对符合条件的点进行后续计算
        x_valid = x_local[valid_mask]
        y_valid = y_local[valid_mask]
        abs_y_valid = abs_y[valid_mask]
        
        # 5. 向量化计算 Nudge 强度因子
        proximity = np.maximum(0.0, 1.0 - (x_valid - 2.0) / 16.0)
        lateral_factor = np.maximum(0.0, 1.0 - (abs_y_valid - 0.8) / 1.7)
        nudge_factor = self.config.get('planning', {}).get('local', {}).get('nudge_strength_factor', 0.06)
        
        nudge_strength = nudge_factor * proximity * lateral_factor
        if ego_speed_ms > 10.0:
            nudge_strength *= 0.5
            
        # 6. 分别计算左右避让微调量
        # y_local > 0 => 障碍物在右边 => 避让向左 (负值)
        right_obs_mask = (y_valid > 0)
        left_obs_mask = ~right_obs_mask
        
        left_nudge = 0.0
        if np.any(right_obs_mask):
            left_nudge = np.min(-nudge_strength[right_obs_mask])
            
        right_nudge = 0.0
        if np.any(left_obs_mask):
            right_nudge = np.max(nudge_strength[left_obs_mask])

        # 【修复】两侧都有障碍物时，将左右微调向量相加抵消，防止盲目乱打方向
        nudge = left_nudge + right_nudge
        return max(-0.05, min(0.05, float(nudge)))

    def _compute_scene_speed_limit_ms(self, ego_loc, ego_yaw_rad, ego_speed_ms, route_waypoints, fused_detections, base_limit_ms):
        """Compute a scene-aware speed cap for NOA."""
        if not route_waypoints:
            return base_limit_ms

        curve_limit = base_limit_ms
        junction_limit = base_limit_ms
        density_limit = base_limit_ms
        weather_limit = base_limit_ms
        route_limit = base_limit_ms

        # 曲率限速：扩展前瞻至 30 个路点（≈60m），三点外接圆半径法 + 物理公式 v=√(a_lat×R)
        # 相比原有偏航角差分阈值法，此方法连续平滑，能在入弯前精确计算安全速度
        sample_count = min(30, len(route_waypoints))
        a_lat_max = self.config.get('planning', {}).get('local', {}).get('a_lat_max', 2.5)  # 最大侧向加速度 (m/s²)，舒适驾驶边界
        if sample_count >= 10:
            min_radius = 10000.0
            # 步长取 4 (约 8m)，在前方轨迹上滑动窗口计算三点外接圆半径
            step = 4
            for i in range(0, sample_count - 2 * step, step):
                p1 = route_waypoints[i].transform.location
                p2 = route_waypoints[i + step].transform.location
                p3 = route_waypoints[i + 2 * step].transform.location
                
                # 计算三角形边长
                a = p1.distance(p2)
                b = p2.distance(p3)
                c = p1.distance(p3)
                
                # 排除共线或重合的点
                if a == 0 or b == 0 or c == 0:
                    continue
                    
                # 海伦公式求面积
                s = (a + b + c) / 2.0
                area_sq = s * (s - a) * (s - b) * (s - c)
                
                if area_sq > 0.01:
                    area = math.sqrt(area_sq)
                    # 外接圆半径 R = abc / 4S
                    radius = (a * b * c) / (4.0 * area)
                    min_radius = min(min_radius, radius)
                    
            if min_radius < 500.0:
                # 物理推导：向心力平衡 → v = √(a_lat_max × R)
                curve_limit = min(curve_limit, math.sqrt(a_lat_max * min_radius))

        # Slow down near junctions / route breaks.
        try:
            carla_map = self.world.get_map() if self.world else None
            if carla_map:
                ego_wp = carla_map.get_waypoint(ego_loc)
                if ego_wp and (ego_wp.is_junction or any(getattr(wp, 'is_junction', False) for wp in route_waypoints[:8])):
                    junction_limit = min(junction_limit, 35.0 / 3.6)
        except Exception:
            pass

        # Traffic density based cap (only count same-direction vehicles).
        forward_close = 0
        near_close = 0
        try:
            carla_map_d = self.world.get_map() if self.world else None
            ego_wp_d = carla_map_d.get_waypoint(ego_loc) if carla_map_d else None
        except Exception:
            carla_map_d = None
            ego_wp_d = None
        for obs in fused_detections or []:
            obs_x, obs_y = obs.get('x', 0.0), obs.get('y', 0.0)
            dx = obs_x - ego_loc.x
            dy = obs_y - ego_loc.y
            x_local = dx * math.cos(ego_yaw_rad) + dy * math.sin(ego_yaw_rad)
            y_local = -dx * math.sin(ego_yaw_rad) + dy * math.cos(ego_yaw_rad)
            # 跳过对向车道车辆，不纳入交通密度统计
            if carla_map_d and ego_wp_d:
                try:
                    obs_wp_d = carla_map_d.get_waypoint(carla.Location(x=obs_x, y=obs_y, z=ego_loc.z))
                    if obs_wp_d and obs_wp_d.road_id == ego_wp_d.road_id and obs_wp_d.lane_id * ego_wp_d.lane_id < 0:
                        continue
                except Exception:
                    pass
            if x_local > 0 and x_local < 35.0 and abs(y_local) < 3.5:
                near_close += 1
                if abs(y_local) < 1.8:
                    forward_close += 1
        if forward_close >= 3:
            density_limit = min(density_limit, 30.0 / 3.6)
        elif near_close >= 5:
            density_limit = min(density_limit, 36.0 / 3.6)

        # Weather cap.
        weather = (self.current_weather or '').lower()
        if weather in ('rainy', 'foggy'):
            weather_limit = min(weather_limit, 35.0 / 3.6)
        elif weather in ('night', 'dusk'):
            weather_limit = min(weather_limit, 42.0 / 3.6)

        route_limit = min(curve_limit, junction_limit, density_limit, weather_limit)
        if ego_speed_ms > 0 and route_limit < ego_speed_ms:
            route_limit = max(route_limit, ego_speed_ms * 0.85)
        return min(base_limit_ms, route_limit)

    def _on_radar(self, data):
        """Store latest radar frame."""
        self.latest_radar_frame = data

    def _on_side_radar_left(self, data):
        """Store latest left side radar frame."""
        self.latest_side_radar_left = data

    def _on_side_radar_right(self, data):
        """Store latest right side radar frame."""
        self.latest_side_radar_right = data

    def _on_radar_front_left(self, data):
        self.latest_radar_front_left = data

    def _on_radar_front_right(self, data):
        self.latest_radar_front_right = data

    def _on_radar_rear(self, data):
        """Store latest rear radar frame."""
        self.latest_radar_rear = data

    def init_subsystems(self):
        """Create all perception/planning/control/scenario subsystems."""
        per_c = self.config.get('perception', {})
        plan_c = self.config.get('planning', {})
        ctrl_c = self.config.get('control', {})
        scen_c = self.config.get('scenario', {})

        # Perception
        self.detector = ObjectDetector(per_c.get('yolo', {}))
        self.logger.info(f"YOLO ObjectDetector loaded successfully (Backend: {getattr(self.detector, 'backend', 'unknown')}).")
        self.fusion = RadarFusion(per_c.get('kalman', {}))
        self.light_detector = TrafficLightDetector(per_c.get('traffic_light', {}))

        # Planning
        self.planner = GlobalPlanner(self.world, plan_c.get('global', {}).get('resolution', 2.0))
        self.local_planner = FrenetPlanner(plan_c, world=self.world)

        # Control
        self.long_ctrl = LongitudinalController(ctrl_c.get('longitudinal', {}))
        self.lateral_ctrl = LateralController(ctrl_c.get('lateral', {}))

        self.supervisor = OvertakingSupervisor(self.config)
        self.sys_supervisor = SystemSupervisor(self.config)
        lane_max_speed_kmh = plan_c.get('local', {}).get('max_speed', 50.0)
        acc_target_kmh = ctrl_c.get('longitudinal', {}).get('acc', {}).get('target_speed_kmh', lane_max_speed_kmh)
        self.long_ctrl.target_speed = max(lane_max_speed_kmh, acc_target_kmh) / 3.6
        lateral_c = ctrl_c.get('lateral', {})
        self.lateral_ctrl = LateralController(lateral_c)

        # CARLA VehiclePIDController (rabbit3~9 pattern)
        carla_pid = ctrl_c.get('carla_pid', {})
        lat_pid = carla_pid.get('lateral', {'K_P': 1.95, 'K_D': 0.2, 'K_I': 0.07, 'dt': 0.1})
        lon_pid = carla_pid.get('longitudinal', {'K_P': 1.0, 'K_D': 0.0, 'K_I': 0.75, 'dt': 0.1})
        self.pid_controller = VehiclePIDController(
            self.ego,
            args_lateral=lat_pid,
            args_longitudinal=lon_pid
        )

        # Scenario
        self.weather_mgr = WeatherManager(self.world, scen_c)
        self.npc_mgr = NPCManager(self.world, self.client, scen_c.get('npc', {}))

        # Logger
        log_c = self.config.get('logging', {})
        self.recorder = CSVRecorder(log_c.get('csv', {}))

        # Behavior Predictor
        self.predictor = BehaviorPredictor(self.config.get('prediction', {}))
        if self.predictor.enabled:
            self.logger.info("BehaviorPredictor loaded successfully.")

    def run(self):
        """Main application entry point."""
        self.connect()
        self.init_pygame()
        self.setup_carla()
        self.init_subsystems()
        self.start_time = time.time()
        self.logger.info("System initialized. Press P to start NOA, WASD for manual.")

        while self.running:
            action = self.dashboard.process_events()
            if action == 'quit':
                break
            elif action == 'toggle_traffic':
                self._toggle_traffic()
            elif action and action.startswith('scenario_'):
                self._setup_demo_scenario(action)
            # Normal processing
            self.tick()

            dt = self.dashboard.delta_time
            self.frame_count += 1

        self.shutdown()

    def _setup_demo_scenario(self, scenario_name):
        """Handle scenario button click from dashboard."""
        self.logger.info(f"Setting up demo scenario: {scenario_name}")
        
        # --- NEW: Teleport to a safe, straight road ---
        carla_map = self.world.get_map()
        spawn_points = carla_map.get_spawn_points()
        import random
        random.shuffle(spawn_points)
        best_transform = spawn_points[0]
        
        for sp in spawn_points:
            wp = carla_map.get_waypoint(sp.location)
            curr = wp
            is_straight = True
            length = 0.0
            while length < 80.0:  # Look for at least 80m of straight road
                next_wps = curr.next(5.0)
                if not next_wps:
                    is_straight = False; break
                nxt = next_wps[0]
                if nxt.is_junction:
                    is_straight = False; break
                # Check for curves (> 3 degrees change per 5m)
                if abs(curr.transform.rotation.yaw - nxt.transform.rotation.yaw) > 3.0:
                    is_straight = False; break
                curr = nxt
                length += 5.0
            if is_straight:
                best_transform = sp
                best_transform.location.z += 0.5  # Prevent ground clipping on teleport
                break
                
        # 1. Teleport and stop ego vehicle
        self.ego.set_target_velocity(carla.Vector3D(0, 0, 0))
        self.ego.set_transform(best_transform)
        # Force a simulation tick so the physics engine updates the ego's new position
        self.world.tick()
        
        # 2. Ask NPCManager to clear world and spawn specific actors ahead of ego
        ego_transform = self.ego.get_transform()
        self.npc_mgr.setup_demo_scenario(scenario_name, ego_transform)
        
        # 3. Reset planner state to avoid ghosts from previous obstacles
        if hasattr(self.planner, 'reset'):
            self.planner.reset()
        self.global_waypoints = []
        
        # 4. Reset all subsystem state to prevent cross-scenario accumulation
        if hasattr(self.local_planner, 'reset'):
            self.local_planner.reset()
        if hasattr(self.sys_supervisor, 'reset'):
            self.sys_supervisor.reset()
        if hasattr(self.supervisor, 'reset'):
            self.supervisor.reset()
        if hasattr(self.long_ctrl, 'reset'):
            self.long_ctrl.reset()
        if hasattr(self.fusion, 'reset'):
            self.fusion.reset()
        
        # 4. Auto-start NOA mode so the ego begins driving immediately
        if self.mode != self.MODE_NOA:
            self.mode = self.MODE_NOA
            self.dashboard.set_mode("NOA")
            self.logger.info("=== Mode auto-switched to NOA for scenario ===")
        
        # Update dashboard traffic state since background traffic is cleared
        self.dashboard.traffic_active = False
        self.dashboard.update_status(f"Scenario {scenario_name.replace('scenario_', '').upper()} loaded. NOA active.", 'info')

    def tick(self):
        """Single simulation tick (executed once per CARLA world tick)."""
        tick_start_time = time.time()
        self._tick_count = getattr(self, '_tick_count', 0) + 1
        # Advance CARLA simulation (one fixed step)
        try:
            self.world.tick()
        except Exception as e:
            self.dashboard.update_status(f"Tick error: {str(e)[:50]}", 'warning')
            return

        # Ensure key states are refreshed each frame.
        pygame.event.pump()

        keys = pygame.key.get_pressed()
        prev_keys = self._prev_keys or keys
        self._prev_keys = keys

        def key_pressed_once(key):
            return keys[key] and not prev_keys[key]

        if key_pressed_once(pygame.K_q) or key_pressed_once(pygame.K_ESCAPE):
            self.running = False
            return

        if key_pressed_once(pygame.K_p):
            self._toggle_mode()

        if key_pressed_once(pygame.K_r):
            self._reset_world()

        # Toggle birdseye view
        if key_pressed_once(pygame.K_b):
            self.birdseye_enabled = not self.birdseye_enabled
            self.logger.info(f"Birdseye view {'enabled' if self.birdseye_enabled else 'disabled'}")

        if key_pressed_once(pygame.K_1):
            self._apply_weather_index(0)
        elif key_pressed_once(pygame.K_2):
            self._apply_weather_index(1)
        elif key_pressed_once(pygame.K_3):
            self._apply_weather_index(2)
        elif key_pressed_once(pygame.K_4):
            self._apply_weather_index(3)
        elif key_pressed_once(pygame.K_5):
            self._apply_weather_index(4)

        ego_loc = self.ego.get_location()
        ego_vel = self.ego.get_velocity()
        ego_yaw_rad = math.radians(self.ego.get_transform().rotation.yaw)
        ego_speed_ms = math.sqrt(ego_vel.x**2 + ego_vel.y**2 + ego_vel.z**2)
        ego_longitudinal_speed_ms = self._get_signed_longitudinal_speed_ms()
        ego_yaw = ego_yaw_rad

        ego_state = {
            'x': ego_loc.x, 'y': ego_loc.y, 'yaw': ego_yaw,
            'speed': ego_speed_ms
        }
        ego_wp = self.world.get_map().get_waypoint(ego_loc) if self.world else None
        ego_lane_yaw = math.radians(ego_wp.transform.rotation.yaw) if ego_wp else ego_yaw

        fused_detections = []
        light_state = 'unknown'
        light_dist = -1.0
        target_speed_override = None
        traj_xy = []
        takeover_recommended = False


        # 核心加固 1：底层硬件级物理雷达横纵向解耦过滤防御网 (全模式、全障碍物生效)
        global_radar_override = 0  # 0: 无危险, 1: 侧方或旁边车道较近(轻微减速), 2: 正前方车道彻底阻挡(强制刹死)
        radar_data = getattr(self, 'latest_radar_frame', [])
        # 整合所有雷达数据（前向 + 左后 + 右后）并转换到主车坐标系
        all_radar_points = []
        
        # 1-3. 向量化雷达提取函数
        def _get_radar_points(frame, offset_x, offset_y, yaw_rad, is_front):
            if not frame: return []
            vel_az_alt_dep = np.array([[det.velocity, det.azimuth, det.altitude, det.depth] for det in frame])
            if len(vel_az_alt_dep) == 0: return []
            vel = vel_az_alt_dep[:, 0]
            az = vel_az_alt_dep[:, 1]
            alt = vel_az_alt_dep[:, 2]
            dep = vel_az_alt_dep[:, 3]
            valid = (dep * np.sin(alt) >= -0.7)
            if not np.any(valid): return []
            az_shifted = az[valid] + yaw_rad
            dep_valid = dep[valid]
            x_local = offset_x + dep_valid * np.cos(az_shifted)
            y_local = offset_y + dep_valid * np.sin(az_shifted)
            v_lon = vel[valid] * np.cos(az_shifted)
            # 使用列表推导式重组，避免隐式转换导致的性能开销
            return [{'x': float(x), 'y': float(y), 'v_lon': float(v), 'det': d, 'is_front': is_front} 
                    for x, y, v, d in zip(x_local, y_local, v_lon, np.array(list(frame))[valid])]

        all_radar_points.extend(_get_radar_points(getattr(self, 'latest_radar_frame', []), 2.0, 0.0, 0.0, True))
        all_radar_points.extend(_get_radar_points(getattr(self, 'latest_side_radar_left', []), 0.0, -1.2, math.radians(-90), False))
        all_radar_points.extend(_get_radar_points(getattr(self, 'latest_side_radar_right', []), 0.0, 1.2, math.radians(90), False))

        # 后方来车预警检测
        rear_vehicle_warning = False
        rear_vehicle_distance = 0.0

        # 【优化3】弯道随动感知：计算当前航向变化率，用于雷达检测的弯道免疫
        # 通过方向盘转角或航向变化率判断是否处于弯道中
        _prev_ego_yaw = getattr(self, '_prev_ego_yaw_for_curve', ego_yaw_rad)
        _yaw_rate = abs((ego_yaw_rad - _prev_ego_yaw + math.pi) % (2 * math.pi) - math.pi) / max(0.05, 0.05)
        self._prev_ego_yaw_for_curve = ego_yaw_rad
        _is_in_curve = _yaw_rate > 0.08  # 航向变化率 > ~4.6°/s 视为弯道
        # 弯道中放宽雷达横向阈值：正前方范围收窄，避免扫到旁边车道
        _local_cfg = self.config.get('planning', {}).get('local', {})
        _curve_lat_threshold = _local_cfg.get('curve_lat_threshold', 1.5) if _is_in_curve else _local_cfg.get('straight_lat_threshold', 1.0)

        if ego_longitudinal_speed_ms > 0.5:
            for pt in all_radar_points:
                x_local = pt['x']
                y_local = pt['y']
                v_lon = pt['v_lon']
                det = pt['det']

                # 后方来车检测：检测车辆后方 (-30m 到 -1m)，横向在本车道内 (abs(y) < 2.0)
                # v_lon > 0.5 表示该物体正在以 > 0.5m/s 的相对速度从后方逼近主车
                if x_local < -1.0 and x_local > -30.0 and abs(y_local) < 2.0 and v_lon > 0.5:
                    rear_vehicle_warning = True
                    if rear_vehicle_distance == 0.0 or abs(x_local) < rear_vehicle_distance:
                        rear_vehicle_distance = abs(x_local)

                # 物体处于主车后方（如倒车遗留散射或身后交通流），直接忽略（除了后方来车检测）
                if x_local <= 0:
                    continue
                    
                if not pt['is_front']:
                    continue  # 侧后方雷达仅用于盲区/后方预警，不参与前方纵向避障控制

                # 【核心修复 2】：引入相对速度门限。det.velocity > 0.1 表示目标正在向自车逼近（或自车正高速冲向静态死物）
                # 远离自车而去的前车将直接被赋予 999.0 的安全 TTC，杜绝前车给油起步时主车莫名其妙急刹
                ttc = det.depth / det.velocity if det.velocity > 0.1 else 999.0

                # 获取目标在世界坐标系的位置
                cos_yaw = math.cos(ego_yaw_rad)
                sin_yaw = math.sin(ego_yaw_rad)
                world_x = ego_loc.x + x_local * cos_yaw - y_local * sin_yaw
                world_y = ego_loc.y + x_local * sin_yaw + y_local * cos_yaw
                obs_loc = carla.Location(x=world_x, y=world_y, z=ego_loc.z)

                carla_map = self.world.get_map()
                ego_wp = carla_map.get_waypoint(ego_loc)
                # 使用 project_to_road=False 避免将路边停车强行吸附到主车道中心
                obs_wp = carla_map.get_waypoint(obs_loc, project_to_road=False, lane_type=carla.LaneType.Any)

                # 混合判定：地图拓扑 + 笛卡尔安全兜底

                map_valid = (obs_wp is not None and ego_wp is not None)

                map_same_lane = (map_valid

                                 and obs_wp.road_id == ego_wp.road_id

                                 and obs_wp.lane_id == ego_wp.lane_id)

                map_adjacent_lane = (map_valid

                                     and obs_wp.road_id == ego_wp.road_id

                                     and abs(obs_wp.lane_id - ego_wp.lane_id) == 1

                                     and (obs_wp.lane_id * ego_wp.lane_id > 0))

                map_oncoming = (map_valid

                                and obs_wp.road_id == ego_wp.road_id

                                and obs_wp.lane_id * ego_wp.lane_id < 0)



                if map_valid:

                    if map_oncoming:

                        is_same_lane = False

                        is_adjacent_lane = False

                    else:

                        # 【优化3】弯道随动：弯道中放宽笛卡尔横向阈值
                        # 弯道时 y_local 因投影压缩会偏小，需要更严格的判定
                        _cart_close_thr = _local_cfg.get('curve_lat_threshold', 1.5) if _is_in_curve else _local_cfg.get('straight_lat_threshold', 1.0)
                        cartesian_close = abs(y_local) <= _cart_close_thr

                        cartesian_fallback_ok = map_same_lane or map_adjacent_lane

                        is_same_lane = (map_same_lane and abs(y_local) <= 1.8) or (cartesian_close and cartesian_fallback_ok)

                        is_adjacent_lane = map_adjacent_lane and not is_same_lane

                else:
                    # 地图无效时，弯道中使用更宽松的横向阈值避免误判
                    _no_map_lat_thr = _local_cfg.get('curve_lat_threshold', 1.5) if _is_in_curve else _local_cfg.get('straight_lat_threshold', 1.0)
                    is_same_lane = abs(y_local) <= _no_map_lat_thr
                    is_adjacent_lane = _no_map_lat_thr < abs(y_local) <= 3.5

                # 状态 A：正前方自车道完全阻挡
                if is_same_lane:
                    # 动态安全距离：底线收缩至 2.0 米
                    dynamic_safe = max(2.0, ego_longitudinal_speed_ms * 1.0)
                    # TTC 极危险(<2.0s)并且目标正在逼近
                    ttc_danger = (ttc < 2.0 and det.velocity > 0.1)
                    # 距离极近死区：仅对正在逼近的目标(det.velocity>0.1)触发
                    # 【关键修复 v2】：静态物体(det.velocity<=0.1)不在此底层触发全制动，
                    #   交由上层 Frenet local_planner 和 longitudinal controller 处理，
                    #   避免弯道中停车道静态车辆被笛卡尔投影误判后直接刹死。
                    dist_danger = (x_local < dynamic_safe and det.velocity > 0.1)
                    if ttc_danger or dist_danger:
                        global_radar_override = 2
                        break  # 触发最高级别制动，立刻终止检测，优先执行安全熔断

                # 状态 B：相邻车道过近（仅在极近距离触发轻微减速）
                elif is_adjacent_lane:
                    if x_local < 5.0:
                        # [修复] 移除此处对相邻车道车辆的减速(global_radar_override = 1)，
                        # 以解决超车/通过相邻车道大车时的犹豫和刹车顿挫问题。
                        # 交由上层 local_planner 控制纵向速度和安全距离。
                        pass

            # ---------------------------------------------------------------
            # 绝对底线安全网：正前方 4 米内有同向车道雷达回波，强制全制动。
            # 增加对向车道豁免，防止窄路会车时误刹。
            # (NumPy 向量化优化版)
            # ---------------------------------------------------------------
            if ego_longitudinal_speed_ms > 0.3 and radar_data and global_radar_override < 2:
                vel_az_alt_dep = np.array([[det.velocity, det.azimuth, det.altitude, det.depth] for det in radar_data])
                if len(vel_az_alt_dep) > 0:
                    z_local = vel_az_alt_dep[:, 3] * np.sin(vel_az_alt_dep[:, 2])
                    x_loc_arr = vel_az_alt_dep[:, 3] * np.cos(vel_az_alt_dep[:, 1])
                    y_loc_arr = vel_az_alt_dep[:, 3] * np.sin(vel_az_alt_dep[:, 1])
                    vel_arr = vel_az_alt_dep[:, 0]
                    
                    valid_mask = (z_local >= -0.7) & (x_loc_arr > 0) & (x_loc_arr < 4.0) & (np.abs(y_loc_arr) < _curve_lat_threshold) & (vel_arr > 0.1)
                    
                    if np.any(valid_mask):
                        _lr_map = self.world.get_map() if self.world else None
                        _lr_ego_wp = _lr_map.get_waypoint(ego_loc) if _lr_map else None
                        
                        dangerous_dets = np.array(list(radar_data))[valid_mask]
                        x_danger = x_loc_arr[valid_mask]
                        y_danger = y_loc_arr[valid_mask]
                        
                        for i in range(len(dangerous_dets)):
                            x_loc, y_loc, det = x_danger[i], y_danger[i], dangerous_dets[i]
                            
                            if _lr_map and _lr_ego_wp:
                                _lr_wx = ego_loc.x + x_loc * math.cos(ego_yaw_rad) - y_loc * math.sin(ego_yaw_rad)
                                _lr_wy = ego_loc.y + x_loc * math.sin(ego_yaw_rad) + y_loc * math.cos(ego_yaw_rad)
                                _lr_obs_wp = _lr_map.get_waypoint(
                                    carla.Location(x=float(_lr_wx), y=float(_lr_wy), z=ego_loc.z), 
                                    project_to_road=False, lane_type=carla.LaneType.Any)
                                if _lr_obs_wp is None:
                                    continue
                                if _lr_obs_wp.road_id != _lr_ego_wp.road_id or _lr_obs_wp.lane_id != _lr_ego_wp.lane_id:
                                    continue
                            
                            global_radar_override = 2
                            self.logger.warning(f"LAST-RESORT BRAKE: radar object at x={x_loc:.1f} y={y_loc:.1f} v={det.velocity:.1f}")
                            break

        # -------------------------------------------------------------
        # 【修复】增加手动模式的视觉融合 AEB 兜底检查
        # 因为手动模式下会跳过 NOA 的 Perception 流程，因此在此独立执行目标检测
        # -------------------------------------------------------------
        if self.mode == self.MODE_MANUAL or keys[pygame.K_w] or keys[pygame.K_s] or keys[pygame.K_a] or keys[pygame.K_d]:
            _img = self._get_camera_image()
            if _img is not None:
                if self._tick_count % 3 == 0:
                    _det = self.detector.detect(_img)
                    _filtered = [d for d in _det if d.get('class_id') in (0, 1, 2, 3, 5, 7)]
                    self._last_manual_filtered = _filtered
                else:
                    _filtered = getattr(self, '_last_manual_filtered', [])
                _ego_trans = self.ego.get_transform()
                _fused = self.fusion.update(_filtered, getattr(self, 'latest_radar_frame', []), _ego_trans)
                
                for obs in _fused:
                    obs_x, obs_y = obs.get('x', 0), obs.get('y', 0)
                    dx = obs_x - ego_loc.x
                    dy = obs_y - ego_loc.y
                    x_local = dx * math.cos(ego_yaw_rad) + dy * math.sin(ego_yaw_rad)
                    y_local = -dx * math.sin(ego_yaw_rad) + dy * math.cos(ego_yaw_rad)
                    
                    if 0 < x_local < 15.0 and abs(y_local) < 1.4:
                        dist = obs.get('distance', x_local)
                        vx, vy = obs.get('vx', 0), obs.get('vy', 0)
                        rel_speed = math.sqrt((vx - ego_vel.x)**2 + (vy - ego_vel.y)**2)
                        ttc = dist / max(rel_speed, 0.1) if rel_speed > 0.1 else 999.0
                        if dist < 1.8 or (ttc < 1.5 and ego_speed_ms > 1.3):
                            global_radar_override = max(global_radar_override, 2)
                            self.logger.warning(f"FUSED AEB TRIGGERED IN MANUAL MODE! dist={dist:.1f}m ttc={ttc:.1f}s")
                            break

        manual_active = keys[pygame.K_w] or keys[pygame.K_s] or keys[pygame.K_a] or keys[pygame.K_d]

        if manual_active:
            # Manual override has priority when keys are pressed.
            steer = -0.4 if keys[pygame.K_a] else (0.4 if keys[pygame.K_d] else 0.0)
            manual_control = None
            if keys[pygame.K_s]:
                forward_speed_ms = max(0.0, ego_longitudinal_speed_ms)
                reverse_speed_ms = max(0.0, -ego_longitudinal_speed_ms)

                if forward_speed_ms > self.manual_reverse_brake_speed_ms:
                    self.manual_reverse_throttle_state = 0.0
                    self.manual_reverse_brake_state = self._step_towards(
                        self.manual_reverse_brake_state, 1.0,
                        self.manual_reverse_brake_ramp)
                    manual_control = carla.VehicleControl(
                        throttle=0.0,
                        brake=self.manual_reverse_brake_state,
                        steer=steer,
                        reverse=False,
                        manual_gear_shift=False)
                else:
                    self.manual_reverse_brake_state = self._step_towards(
                        self.manual_reverse_brake_state, 0.0,
                        self.manual_reverse_brake_ramp)
                    speed_ratio = 0.0
                    if self.manual_reverse_speed_limit_ms > 0:
                        speed_ratio = min(1.0, reverse_speed_ms / self.manual_reverse_speed_limit_ms)
                    target_throttle = self.manual_reverse_throttle * max(0.15, 1.0 - speed_ratio)
                    self.manual_reverse_throttle_state = self._step_towards(
                        self.manual_reverse_throttle_state, target_throttle,
                        self.manual_reverse_throttle_ramp)
                    manual_control = carla.VehicleControl(
                        throttle=self.manual_reverse_throttle_state,
                        brake=self.manual_reverse_brake_state,
                        steer=steer,
                        reverse=True,
                        manual_gear_shift=False)
            elif keys[pygame.K_w]:
                self.manual_reverse_throttle_state = 0.0
                self.manual_reverse_brake_state = 0.0
                manual_control = carla.VehicleControl(throttle=0.6, brake=0.0, steer=steer, reverse=False)
            else:
                self.manual_reverse_throttle_state = 0.0
                self.manual_reverse_brake_state = 0.0
                manual_control = carla.VehicleControl(throttle=0.0, brake=0.0, steer=steer, reverse=False)

# ---- 【修改位置 2：拦截手动控制按键，防止故意撞墙】 ----
            if manual_control is not None:
                # 仅在前进挡状态下拦截，倒车时予以豁免，方便脱困
                if not getattr(manual_control, 'reverse', False):
                    if global_radar_override == 2:
                        # 2级极限危险：前方撞死物，强制切断手动油门并全制动刹死
                        manual_control.throttle = 0.0
                        manual_control.brake = 1.0
                    elif global_radar_override == 1:
                        # 1级潜在危险：旁边车太近，禁止加速，并平滑施加至少 0.4 的减速阻尼
                        manual_control.throttle = 0.0
                        manual_control.brake = max(manual_control.brake, 0.4)
            self.ego.apply_control(manual_control)

        elif self.mode == self.MODE_NOA:
            is_aeb = False
            ego_transform = self.ego.get_transform()
            ego_loc = ego_transform.location

            # [NEW] Tick NPC Manager for dynamic scenario triggers
            if getattr(self, 'npc_mgr', None):
                if hasattr(self.npc_mgr, 'tick'):
                    self.npc_mgr.tick(ego_transform)

            # Get camera image for perception
            img = self._get_camera_image()
            if img is not None:
                # YOLO detection (Decimated: runs every 3 ticks)
                if self._tick_count % 3 == 0:
                    detections = self.detector.detect(img)
                    filtered = [d for d in detections if d.get('class_id') in (0, 1, 2, 3, 5, 7)]
                    self._last_noa_filtered = filtered
                else:
                    filtered = getattr(self, '_last_noa_filtered', [])

                # Radar fusion — merge all 3 radars into one list
                # Front radar: azimuth is already relative to ego forward direction
                # Side radars: offset azimuth by sensor yaw (±90°) to make it ego-relative
                # NOTE: RadarDetection is a C++ type — cannot be constructed from Python.
                # Use SimpleNamespace wrappers that expose the same attributes.
                import types as _types
                radar_data = list(getattr(self, 'latest_radar_frame', []))

                # Left side radar (yaw = -90°): add -90° offset to azimuth
                for det in getattr(self, 'latest_side_radar_left', []):
                    if det.depth * math.sin(det.altitude) < -0.7:
                        continue
                    radar_data.append(_types.SimpleNamespace(
                        depth=det.depth,
                        azimuth=det.azimuth - 90.0,
                        altitude=det.altitude,
                        velocity=-det.velocity,
                    ))

                # Right side radar (yaw = +90°): add +90° offset to azimuth
                for det in getattr(self, 'latest_side_radar_right', []):
                    if det.depth * math.sin(det.altitude) < -0.7:
                        continue
                    radar_data.append(_types.SimpleNamespace(
                        depth=det.depth,
                        azimuth=det.azimuth + 90.0,
                        altitude=det.altitude,
                        velocity=-det.velocity,
                    ))

                fused_objects = self.fusion.update(filtered, radar_data, ego_transform)
                
                # Compute TTC
                ego_v = carla.Vector3D(ego_vel.x, ego_vel.y, ego_vel.z)
                for obs in fused_objects:
                    vx, vy = obs.get('vx', 0), obs.get('vy', 0)
                    rel_vel = carla.Vector3D(vx - ego_vel.x, vy - ego_vel.y, 0)
                    dist = obs.get('distance', 999)
                    speed = math.sqrt(rel_vel.x**2 + rel_vel.y**2)
                    obs['ttc'] = round(dist / max(speed, 0.1), 2) if speed > 0.1 else 999.0

                fused_detections = fused_objects

                # ---------------------------------------------------------------
                # Multi-Radar Obstacle Injection (Surround Safety Net)
                # Fuse front and side radars to provide full 360 coverage for
                # MOBIL lane-change and longitudinal collision avoidance.
                # ---------------------------------------------------------------
                carla_map = self.world.get_map() if self.world else None
                # Call inject_surround_radar with exactly 10 arguments (front, left, right, front_left, front_right, rear, transform, ego_vel, map, detections)
                self.fusion.inject_surround_radar(
                    front_radar=getattr(self, 'latest_radar_frame', []),
                    left_radar=getattr(self, 'latest_side_radar_left', []),
                    right_radar=getattr(self, 'latest_side_radar_right', []),
                    front_left_radar=getattr(self, 'latest_radar_front_left', []),
                    front_right_radar=getattr(self, 'latest_radar_front_right', []),
                    rear_radar=getattr(self, 'latest_radar_rear', []),
                    ego_transform=self.ego.get_transform(),
                    carla_map=carla_map,
                    fused_detections=fused_detections
                )

                # Behavior Prediction: 对每个跟踪目标预测意图
                self.predictor.update(fused_detections, ego_state, carla_map, self.ego.get_transform())

                # 【修复】路口内鬼探头豁免：检测自车是否在十字路口内
                _ghost_ego_wp = carla_map.get_waypoint(ego_loc) if carla_map else None
                _ghost_ego_in_junction = _ghost_ego_wp.is_junction if _ghost_ego_wp else False

                # Check if blocked in lane and takeover is recommended
                for obs in fused_detections:
                    obs_x, obs_y = obs.get('x', 0.0), obs.get('y', 0.0)
                    dx = obs_x - ego_loc.x
                    dy = obs_y - ego_loc.y
                    x_local = dx * math.cos(ego_yaw_rad) + dy * math.sin(ego_yaw_rad)
                    y_local = -dx * math.sin(ego_yaw_rad) + dy * math.cos(ego_yaw_rad)
                    if 0.0 < x_local < 15.0 and abs(y_local) <= 1.8:
                        if ego_speed_ms < 1.0:
                            takeover_recommended = True
                            
                    # 【核心修复】：Cross-Traffic TTC 鬼探头防护
                    # 针对横穿马路的行人或侧面高速驶来的车辆（在车道外但正在逼近中心线）
                    obs_class = obs.get('class_name', '')
                    is_vulnerable = obs_class in ('person', 'bicycle', 'motorcycle')
                    
                    # 【新增：弱势群体“零秒预判”刹车】
                    # 行人和自行车只要出现在车头 12 米内，且横向距离 < 3.0 米，无视其当前速度，直接防守！
                    if is_vulnerable and 0.0 < x_local < 12.0 and abs(y_local) < 3.0:
                        global_radar_override = 2
                        self.logger.warning(f"ANTICIPATORY AEB: Vulnerable user at x={x_local:.1f} y={y_local:.1f}")
                        continue

                    if 0.0 < x_local < 30.0 and abs(y_local) > 1.35 and obs_class != 'radar_object':
                        # 【修复】路口豁免：在十字路口中，交叉方向正常通行的车辆不应触发鬼探头 AEB
                        # 仅保留对行人 (person) 和自行车 (bicycle/motorcycle) 的横穿防护
                        if _ghost_ego_in_junction and not is_vulnerable:
                            continue
                        obs_vx, obs_vy = obs.get('vx', 0.0), obs.get('vy', 0.0)
                        # 计算障碍物在自车局部坐标系下的横纵向速度
                        vy_local = -obs_vx * math.sin(ego_yaw_rad) + obs_vy * math.cos(ego_yaw_rad)
                        vx_local = obs_vx * math.cos(ego_yaw_rad) + obs_vy * math.sin(ego_yaw_rad)
                        
                        # 过滤同向行驶的车辆（避免我们在变道打方向时，将平行的旁车误认为横穿车辆）
                        obs_speed_sq = obs_vx**2 + obs_vy**2
                        if obs_speed_sq > 0.5:
                            obs_heading = math.atan2(obs_vy, obs_vx)
                            heading_diff = abs(math.atan2(math.sin(obs_heading - ego_yaw_rad), math.cos(obs_heading - ego_yaw_rad)))
                            if heading_diff < math.radians(35):
                                continue  # 同向车辆，忽略鬼探头检测
                        
                        
                        # 判断是否在向我们靠近（y为正说明在右侧，需要vy为负才能靠近；反之亦然）
                        closing_lat_speed = -vy_local if y_local > 0 else vy_local
                        
                        if closing_lat_speed > 1.0:  # 横向靠近速度大于 1m/s
                            lat_ttc = abs(y_local) / closing_lat_speed
                            # 预测它穿越中线时的纵向位置
                            x_crossing = x_local + vx_local * lat_ttc
                            # 预测我们在相同时间到达的纵向位置
                            ego_x_crossing = ego_speed_ms * lat_ttc
                            
                            # 如果两者在未来相遇时纵向重合（考虑车宽容忍度），且时间紧迫（<2.5s）
                            if abs(x_crossing - ego_x_crossing) < 5.5 and lat_ttc < 2.5:
                                global_radar_override = 2  # 触发底层绝对物理 AEB
                                self.logger.warning(f"GHOST PROBE AEB: Cross traffic detected! TTC={lat_ttc:.1f}s")

                # Traffic light detection — use CARLA native API (accurate trigger volume)
                # Falls back to CV-based detection only if native API returns unknown
                tl_native = self.light_detector.detect_native(self.ego)
                if tl_native.get('at_traffic_light', False):
                    light_state = tl_native['state']
                    light_dist = tl_native.get('distance', 0.0)
                else:
                    # CV fallback only when very close (within 25m) to reduce false positives
                    tl_result = self.light_detector.detect(img)
                    light_dist = tl_result.get('distance', -1)
                    if 0 < light_dist < 25:
                        light_state = tl_result.get('state', 'unknown')

                if light_state in ('red', 'yellow'):
                    target_stop = max(0.0, (light_dist - 3.0) / 1.5)
                    target_speed_override = target_stop if target_speed_override is None else min(target_speed_override, target_stop)

                # --- Planning & Dynamic Waypoint Pruning ---
            if not self.global_waypoints:
                self._plan_initial_route()

                # =========================================================================
                # 工业级加固：基于前后向量点积的单调递增路径投影网络
                # =========================================================================
            if self.global_waypoints:
                # 1. 建立单调记忆指针，防止历史帧初始化异常
                if not hasattr(self, '_prev_match_idx'):
                    self._prev_match_idx = 0
                
                # 2. 适当放宽前视邻域搜索窗口（从 6 放宽到 12，给急弯更多的预瞄时间）
                search_limit = min(12, len(self.global_waypoints))
                search_window = self.global_waypoints[:search_limit]
                
                best_idx = 0
                min_lateral_dist = float('inf')
                
                # 获取自车车头的方向向量
                ego_forward = self.ego.get_transform().get_forward_vector()
                
                for i, wp in enumerate(search_window):
                    wp_loc = wp.transform.location
                    dx = ego_loc.x - wp_loc.x
                    dy = ego_loc.y - wp_loc.y
                    dist = math.hypot(dx, dy)
                    
                    # 引入航向内积过滤：计算路径点切线与主车航向的夹角
                    wp_yaw = math.radians(wp.transform.rotation.yaw)
                    wp_forward_x = math.cos(wp_yaw)
                    wp_forward_y = math.sin(wp_yaw)
                    heading_dot = ego_forward.x * wp_forward_x + ego_forward.y * wp_forward_y
                    
                    # 行业标准过滤：完美允许 90 度十字路口急弯（dot ≈ 0.0），但依然能严密屏蔽掉头或对向车道（dot < -0.15）
                    if heading_dot < -0.15 and len(search_window) > 1:
                        continue
                        
                    if dist < min_lateral_dist:
                        min_lateral_dist = dist
                        best_idx = i

                # 3. 顺畅切除已经行驶过去的历史无效路点，确保索引绝对单调非负前进
                if best_idx > 0:
                    self.global_waypoints = self.global_waypoints[best_idx:]
                    self._prev_match_idx += best_idx
                
                # 4. 当 300 米路点消耗完毕或遭遇意外截断时，平滑无缝触发续接拓扑长路
                if len(self.global_waypoints) < 15:
                    self.global_waypoints.clear()
                    self._plan_initial_route()

            cfg_max_speed_ms = self.config.get('planning', {}).get('local', {}).get('max_speed', 50.0) / 3.6
            traj_xy = []
            lc_direction = None
            no_route = not self.global_waypoints
            if not no_route:
                traj_xy, target_speed, lc_direction = self.local_planner.plan(
                    ego_state, self.global_waypoints[:60], fused_detections)
                # Respect configured max speed on clear road, but still allow safety overrides to lower it.
                scene_limit_ms = self._compute_scene_speed_limit_ms(
                    ego_loc, ego_yaw_rad, ego_speed_ms, self.global_waypoints[:50], fused_detections, cfg_max_speed_ms)
                
                # 计算当前场景的综合限速
                current_limit = scene_limit_ms
                if target_speed is not None:
                    current_limit = min(current_limit, max(target_speed, scene_limit_ms * 0.85))
                
                # 【核心修复】：绝不能无条件覆盖 target_speed_override，否则会抹去之前计算的红绿灯平滑刹车曲线
                if target_speed_override is None:
                    target_speed_override = current_limit
                else:
                    target_speed_override = min(target_speed_override, current_limit)

                # [NEW] Overtake acceleration boost: during active overtake, ensure ego
                # accelerates through the maneuver instead of lingering beside the target.
                if getattr(self.local_planner, '_overtaking', False):
                    min_overtake_speed = cfg_max_speed_ms * 0.5
                    if target_speed_override is None:
                        target_speed_override = min_overtake_speed
                    else:
                        target_speed_override = max(target_speed_override, min_overtake_speed)

                # 保守的边界安全兜底：当车辆横向/航向误差持续增大时，轻微降低目标速度，
                # 让车辆有更多时间回到车道中心，但不改变正常巡航和变道风格。
                # 【修复 v4】：弯道中第5个路点的航向与自车天然存在大角度差，
                #   使用第3个路点(≈6m)计算横向误差（更精确），偏航误差使用最近路点
                if self.global_waypoints:
                    # 横向误差：使用较近路点(第3个)计算，更精确反映真实偏离
                    _lat_ref_idx = min(3, len(self.global_waypoints) - 1)
                    lat_ref_wp = self.global_waypoints[_lat_ref_idx]
                    lat_ref_loc = lat_ref_wp.transform.location
                    dx_le = ego_loc.x - lat_ref_loc.x
                    dy_le = ego_loc.y - lat_ref_loc.y
                    lat_ref_yaw = math.radians(lat_ref_wp.transform.rotation.yaw)
                    lateral_error = abs(-dx_le * math.sin(lat_ref_yaw) + dy_le * math.cos(lat_ref_yaw))
                    # 偏航误差：使用最近路点(第1个)，避免弯道累积偏航干扰
                    _yaw_ref_idx = min(1, len(self.global_waypoints) - 1)
                    yaw_ref_wp = self.global_waypoints[_yaw_ref_idx]
                    yaw_ref_yaw = math.radians(yaw_ref_wp.transform.rotation.yaw)
                    yaw_error = abs((ego_yaw_rad - yaw_ref_yaw + math.pi) % (2 * math.pi) - math.pi)
                    if lateral_error > 0.9 or yaw_error > math.radians(15.0):
                        target_speed_override = min(target_speed_override, cfg_max_speed_ms * 0.92)
                    if lateral_error > 1.4 or yaw_error > math.radians(22.0):
                        target_speed_override = min(target_speed_override, cfg_max_speed_ms * 0.85)

                # 在危险边界附近，优先保持平稳而不是提速，避免出界时控制动作过激
                # 修复：仅在非完全刹停状态下应用此下限，避免覆盖红绿灯/AEB的 0.0 指令
                if target_speed_override > 0.5:
                    target_speed_override = max(target_speed_override, 1.0)

                # Execute lane change if recommended by planner and cooldown has elapsed
                if lc_direction in ('left', 'right'):
                    cooldown = self.config.get('planning', {}).get('lane_change', {}).get('duration_threshold_s', 5.0)
                    if time.time() - self.last_lane_change_time > cooldown:
                        if not hasattr(self, 'lane_change_request_dir'):
                            self.lane_change_request_dir = None
                            self.lane_change_request_ticks = 0
                        
                        if lc_direction == self.lane_change_request_dir:
                            self.lane_change_request_ticks += 1
                        else:
                            self.lane_change_request_dir = lc_direction
                            self.lane_change_request_ticks = 1
                            
                        if self.lane_change_request_ticks >= 2:
                            # 第三层防线：笛卡尔坐标安全复核 (Cartesian Safety Check)
                            # 彻底防止旁车盲区撞车！
                            cos_yaw = math.cos(ego_yaw_rad)
                            sin_yaw = math.sin(ego_yaw_rad)
                            cartesian_safe = True
                            
                            for obs in fused_detections:
                                obs_x = obs.get('x', 0)
                                obs_y = obs.get('y', 0)
                                dx = obs_x - ego_loc.x
                                dy = obs_y - ego_loc.y
                                x_local = dx * cos_yaw + dy * sin_yaw
                                y_local = -dx * sin_yaw + dy * cos_yaw
                                
                                # 跳过太远的车
                                if x_local < -8.0 or x_local > 25.0:
                                    continue
                                    
                                # 判断是否在目标变道侧的危险区域内
                                is_danger = False
                                if lc_direction == 'left' and -5.5 < y_local < -1.0:
                                    is_danger = True
                                elif lc_direction == 'right' and 1.0 < y_local < 5.5:
                                    is_danger = True
                                    
                                if is_danger:
                                    # 基于车速动态扩展纵向安全距离
                                    obs_speed = math.hypot(obs.get('vx', 0), obs.get('vy', 0))
                                    rel_speed = ego_speed_ms - obs_speed
                                    # 如果对方比我们快，后方盲区更大；如果我们比对方快，前方盲区更大
                                    back_clearance = -5.0 + min(0.0, rel_speed * 1.5)
                                    front_clearance = 6.0 + max(0.0, rel_speed * 1.5)
                                    
                                    if back_clearance < x_local < front_clearance:
                                        cartesian_safe = False
                                        self.logger.warning(f"Cartesian safety check rejected {lc_direction} lane change due to parallel vehicle at x={x_local:.1f}, y={y_local:.1f}")
                                        break
                                        
                            if cartesian_safe:
                                lane_dir = lc_direction
                                self.logger.info(f"Triggering immediate lane change: {lane_dir}")
                                new_wps = self.local_planner.execute_lane_change(
                                    ego_loc, max(18.0, ego_speed_ms * 3.6), direction=lane_dir, goal_location=self.goal_location)
                                if new_wps:
                                    self.global_waypoints = new_wps
                                    self.last_lane_change_time = time.time()
                                    self._last_lc_dir_for_lights = lane_dir
                                    self.lane_change_request_dir = None
                                    self.lane_change_request_ticks = 0
                                    
                                    # 【核心修复】：立即抛弃陈旧的局部轨迹，防止底层控制依然跟着原车道跑
                                    traj_xy = []
                                    lc_direction = None
                                    
                                    self.logger.info(f"Executing lane change: {lane_dir}. Re-planned {len(new_wps)} waypoints.")
                                else:
                                    self.logger.warning(f"execute_lane_change to {lane_dir} failed (returned empty path).")
                                    self.dashboard.update_status(f"Lane Change: {lane_dir.upper()} Failed", 'info')
                            else:
                                # 复位请求，等待安全再试
                                self.lane_change_request_dir = None
                                self.lane_change_request_ticks = 0
                else:
                    self.lane_change_request_dir = None
                    self.lane_change_request_ticks = 0

                # 持续偏航/横向误差过大时，强制要求重新规划更激进的路径
                # 【关键修复 v4】：弯道中 ref_wp(第5个路点)的航向与自车天然存在大角度差，
                #   导致弯道中此条件始终满足，触发无限循环 replanning。
                #   修复策略：
                #   (a) 使用更远的前瞻路点(第15个)计算偏航误差，弯道中15个路点(≈30m)的
                #       累积偏航角远大于18°是正常的，不应触发replan
                #   (b) 增加曲率感知：先计算前方路点的曲率，弯道中放宽阈值
                #   (c) 增加 replanning 冷却时间，防止高频循环
                lateral_error = 0.0
                yaw_error = 0.0
                _curve_yaw_total = 0.0
                _is_curved = False
                if self.global_waypoints:
                    # 计算前方曲率（用于弯道感知）
                    _curve_sample = min(15, len(self.global_waypoints))
                    if _curve_sample >= 3:
                        _py = math.radians(self.global_waypoints[0].transform.rotation.yaw)
                        for _cwp in self.global_waypoints[1:_curve_sample]:
                            _cy = math.radians(_cwp.transform.rotation.yaw)
                            _curve_yaw_total += abs((_cy - _py + math.pi) % (2 * math.pi) - math.pi)
                            _py = _cy
                    _is_curved = _curve_yaw_total > math.radians(15.0)  # 前方15个路点累积偏航>15°视为弯道

                    # 【核心修复】：必须使用自车当前位置最近的路点(第1个)来计算真实的物理偏差，
                    # 绝对不能使用远处的路点(如第15个)！否则在十字路口/90度弯道处，
                    # 远处的偏航角与自车必然相差90度，导致算出极大的虚假横向和偏航误差，疯狂触发重规划。
                    _ref_idx = min(1, len(self.global_waypoints) - 1)
                    ref_wp = self.global_waypoints[_ref_idx]
                    ref_loc = ref_wp.transform.location
                    dx = ego_loc.x - ref_loc.x
                    dy = ego_loc.y - ref_loc.y
                    ref_yaw = math.radians(ref_wp.transform.rotation.yaw)
                    
                    # 【核心修复 1】：车辆在避障或变道时的物理偏差是“合法”的！
                    # 我们必须将车辆预期的目标偏差 (best_d_target) 从物理偏差中扣除，
                    # 只有当车辆连“预期的避障轨迹”都没跟上时，才算作 Tracking Error。
                    raw_lat_dev = -dx * math.sin(ref_yaw) + dy * math.cos(ref_yaw)
                    best_d_target = getattr(self.local_planner, '_best_d_target', 0.0)
                    # CARLA 坐标系换算：raw_lat_dev 等于 -ego_d，因此预期偏移应为 -best_d_target
                    lateral_error = abs(raw_lat_dev - (-best_d_target))
                    yaw_error = abs((ego_yaw_rad - ref_yaw + math.pi) % (2 * math.pi) - math.pi)

                # 弯道中大幅放宽阈值，避免弯道正常行驶时误触发replanning
                _local_cfg = self.config.get('planning', {}).get('local', {})
                _lat_threshold = _local_cfg.get('replan_lat_threshold_curved', 2.5) if _is_curved else _local_cfg.get('replan_lat_threshold_straight', 1.2)
                _yaw_threshold = math.radians(_local_cfg.get('replan_yaw_threshold_curved_deg', 35.0)) if _is_curved else math.radians(_local_cfg.get('replan_yaw_threshold_straight_deg', 18.0))

                # replanning 冷却时间：距上次replan至少2秒(40帧)，防止城市环境下高频重规划
                _replan_cooldown = getattr(self, '_last_replan_tick', -100)
                _current_tick = getattr(self, '_tick_count', 0)
                _replan_allowed = (_current_tick - _replan_cooldown) > 40

                if (lateral_error > _lat_threshold or yaw_error > _yaw_threshold) and _replan_allowed:
                    if hasattr(self, 'sys_supervisor') and self.sys_supervisor:
                        self.sys_supervisor.max_speed_hold_ticks = max(self.sys_supervisor.max_speed_hold_ticks, 5)
                    if self.global_waypoints:
                        aggressive = self.local_planner.plan(
                            ego_state, self.global_waypoints[:30], fused_detections)[0]
                        if aggressive:
                            self.logger.info("Replanning with stronger lateral/yaw deviation due to sustained tracking error.")
                            self._last_replan_tick = _current_tick
                            self.global_waypoints = self.global_waypoints[:max(1, len(self.global_waypoints)//2)]
                            self._plan_initial_route()

            # --- Control ---
            sys_state = {}
            if no_route:
                throttle = 0.0
                brake = 1.0
                steer = 0.0
                self.dashboard.update_status("No route: holding brake", 'warning')
            else:
                obstacle_transforms = []
                for obs in fused_detections:
                    # 【修复5】：强制同步Z轴高度，消除 AEB 判定时的俯仰角盲区
                    obs_tf = carla.Transform(carla.Location(
                        x=obs.get('x', 0), 
                        y=obs.get('y', 0), 
                        z=ego_loc.z)) 
                    obstacle_transforms.append(obs_tf)
                # [Supervisor Update]
                best_d = getattr(self.local_planner, '_best_d_target', 0.0)
                supervisor_state = self.supervisor.update(ego_state, fused_detections, lc_direction, best_d)

                cmd_long = self.long_ctrl.step(
                    ego_speed_ms, fused_detections, target_speed_override,
                    ego_transform=ego_transform,
                    obstacle_transforms=obstacle_transforms,
                    carla_map=self.world.get_map(),
                    # 传入当前规划路点，用于在弯道/路口过滤车道外的虚警障碍物
                    route_waypoints=self.global_waypoints[:50],
                    supervisor_state=supervisor_state)
                
                # [NEW] AEB 锁中保护机制 (强制直线刹停，禁用所有横向避让以防侧滑)
                # 提前汇总所有的 AEB 触发条件（包括鬼探头）
                is_aeb = cmd_long.get('aeb_triggered', False) or self.long_ctrl.aeb_active or global_radar_override == 2

                # 【终极核心修复】：彻底抛弃局部轨迹拼接，直接采用双控制器动态无缝切换！
                ego_d_current = getattr(self.local_planner, '_ego_d', 0.0)
                is_large_offset = abs(ego_d_current) > 0.5 or getattr(self.local_planner, 'is_bypassing', False)
                
                if is_aeb:
                    # 【关键修复】：AEB 触发期间，强制方向盘回正（直线刹停是最安全的，防止侧滑撞到旁边的车）
                    steer = 0.0
                else:
                    # 极低速域时强制回退到 Stanley 保证绝对刹停方向一致性
                    if ego_speed_ms < 2.0:
                        self.lateral_ctrl.algorithm = 'stanley'
                    else:
                        self.lateral_ctrl.algorithm = 'pure_pursuit' if is_large_offset else 'stanley'
                    
                    lane_lock_wps = self.global_waypoints[:50] if supervisor_state['mode'] == 'OVERTAKE' else None
                    steer = self.lateral_ctrl.step(ego_state, self.global_waypoints[:50], lane_lock=lane_lock_wps)

                # 障碍物微调转向：对车道边缘的停车/旁车施加微小方向偏移，平滑绕行
                if is_aeb:
                    raw_nudge = 0.0  # AEB 期间禁止任何微调
                else:
                    raw_nudge = self._compute_obstacle_nudge(ego_loc, ego_yaw_rad, ego_speed_ms, fused_detections)
                
                # 指数平滑滤波，防止方向突变引起抖动
                prev_nudge = getattr(self, '_prev_nudge_steer', 0.0)
                nudge_steer = prev_nudge * 0.7 + raw_nudge * 0.3
                self._prev_nudge_steer = nudge_steer
                steer = max(-1.0, min(1.0, steer + nudge_steer))

                # 【关键修复】：停车后保持方向盘不动，防止起步瞬间因 Stanley 计算的巨大误差导致急打方向（撞上旁车）
                if ego_speed_ms < 0.2:
                    steer = getattr(self, '_prev_stopped_steer', steer)
                else:
                    self._prev_stopped_steer = steer

                throttle = cmd_long['throttle']
                brake = cmd_long['brake']

                # 级别 1 (最高优先级)：YOLO 系统触发 AEB，或底层雷达判定正前方本车道死物彻底阻挡
                
                # 级别 2 (次高优先级)：底层雷达判定旁边有未识别的墙壁或车辆过近，轻微减速
                if global_radar_override == 1:
                    throttle = min(throttle, 0.15)
                    brake = max(brake, 0.15)
                    
                route_pending = len(self.global_waypoints) > 0 and len(self.global_waypoints) < 12
                mode_is_noa = (self.mode == self.MODE_NOA)
                carla_map = self.world.get_map() if self.world else None
                
                # Hand over to SystemSupervisor for AEB Hysteresis, Light Logic, NOA Crawl, and Auto-Reverse
                sys_state = self.sys_supervisor.step(
                    is_aeb, throttle, brake, steer, target_speed_override, 
                    ego_speed_ms, ego_loc, ego_yaw_rad, fused_detections, carla_map, 
                    route_pending, mode_is_noa, cfg_max_speed_ms, light_state, light_dist
                )
                
                throttle = sys_state['throttle']
                brake = sys_state['brake']
                steer = sys_state['steer']
                target_speed_override = sys_state['target_speed_override']
                
                if sys_state['takeover_recommended']:
                    takeover_recommended = True
                    
                if sys_state['dashboard_msg']:
                    self.dashboard.update_status(sys_state['dashboard_msg'], sys_state['dashboard_level'])

            control = carla.VehicleControl(
                throttle=throttle, brake=brake, steer=steer,
                reverse=sys_state.get('auto_reversing', False),
                manual_gear_shift=False)
            self.ego.apply_control(control)
            
            # -------------------------------------------------------------
            # Vehicle Light Control (Turn signals, Headlights, Brake lights)
            # -------------------------------------------------------------
            try:
                import carla as _carla
                light_state_enum = _carla.VehicleLightState.NONE
                
                # 1. 晚上开启近光灯
                weather_name = (self.current_weather or '').lower()
                if weather_name in ('night', 'dusk'):
                    light_state_enum |= _carla.VehicleLightState.LowBeam
                    
                # 2. 刹车亮刹车灯
                if brake > 0.1 or is_aeb:
                    light_state_enum |= _carla.VehicleLightState.Brake
                    
                # 3. 倒车亮倒车灯
                if control.reverse:
                    light_state_enum |= _carla.VehicleLightState.Reverse
                    
                # 4. 变道和转弯打灯
                blinker_active = False
                lc_dir = None
                
                # 获取变道状态
                time_since_lc = time.time() - getattr(self, 'last_lane_change_time', 0)
                if time_since_lc < 3.0:
                    lc_dir = getattr(self, '_last_lc_dir_for_lights', None)
                
                if lc_dir == 'left':
                    light_state_enum |= _carla.VehicleLightState.LeftBlinker
                    blinker_active = True
                elif lc_dir == 'right':
                    light_state_enum |= _carla.VehicleLightState.RightBlinker
                    blinker_active = True
                    
                # 如果没在变道，看前方是否有较大弯道/转弯 (十字路口)
                if not blinker_active and self.global_waypoints:
                    lookahead = min(15, len(self.global_waypoints))
                    if lookahead >= 5:
                        start_yaw = math.radians(self.global_waypoints[0].transform.rotation.yaw)
                        end_yaw = math.radians(self.global_waypoints[lookahead-1].transform.rotation.yaw)
                        yaw_diff = (end_yaw - start_yaw + math.pi) % (2 * math.pi) - math.pi
                        if yaw_diff > math.radians(30):
                            light_state_enum |= _carla.VehicleLightState.RightBlinker
                        elif yaw_diff < -math.radians(30):
                            light_state_enum |= _carla.VehicleLightState.LeftBlinker
                            
                self.ego.set_light_state(_carla.VehicleLightState(light_state_enum))
            except Exception as e:
                pass

            # 【物理外挂暴力刹车】
            # 当物理制动(brake=1.0)不足以在极短距离内刹停时，强制介入并衰减动能，确保在 18m 内暴力刹停。
            if is_aeb:
                v = self.ego.get_velocity()
                # 【极限防撞优化】：动能衰减乘数下调至 0.70（20帧内即可几乎将速度清零），极限刹停距离缩短至 2.3 米
                self.ego.set_target_velocity(carla.Vector3D(v.x * 0.70, v.y * 0.70, v.z))

            # Logging
            ts = time.time() - self.start_time
# 【修改】：只要有一项满足刹死条件，即在 CSV 数据表中归档为 AEB 激活
            is_aeb = self.long_ctrl.aeb_active or global_radar_override == 2
            self.recorder.log_ego(ts, self.ego, {'throttle': throttle, 'steer': steer, 'brake': brake},
                                  self.mode, self.current_weather, is_aeb)
            self.recorder.log_perception(ts, fused_detections)
            if self.frame_count % 5 == 0:
                self.recorder.flush()

          # 修改位置 4：滑行未操作状态下的硬件制动兜底
        elif self.mode == self.MODE_MANUAL:
            if ego_longitudinal_speed_ms > 0.5:
                if global_radar_override == 2:
                    self.ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))  # 强制刹死
                elif global_radar_override == 1:
                    self.ego.apply_control(carla.VehicleControl(throttle=0.0, brake=0.4))  # 稍微减速
                else:
                    self.ego.apply_control(carla.VehicleControl(throttle=0.0, brake=0.2))  # 常规滑行
            else:
                self.ego.apply_control(carla.VehicleControl(throttle=0.0, brake=0.2))

        elif self.mode == self.MODE_STANDBY:
            # Brake until stopped
            if ego_speed_ms < 0.1:
                self.ego.apply_control(carla.VehicleControl(brake=0))
            else:
                self.ego.apply_control(carla.VehicleControl(brake=1.0))

        # Update HUD
# ---- 【修改位置 5：仪表盘状态信息全面绑定】 ----
        self.dashboard.set_mode("MANUAL" if manual_active else self.mode)

        # 计算综合制动状态（NOA模式下合并校验，其余手动/滑行模式下由底层 2 级危险判定决定）
        is_aeb = (self.long_ctrl.aeb_active or global_radar_override == 2) if self.mode == self.MODE_NOA else (global_radar_override == 2)

        # 计算侧向盲区/DOW警告（检测左右侧来车）
        blind_spot_active = False
        for obs in fused_detections:
            obs_x, obs_y = obs.get('x', 0.0), obs.get('y', 0.0)
            dx = obs_x - ego_loc.x
            dy = obs_y - ego_loc.y
            x_local = dx * math.cos(ego_yaw_rad) + dy * math.sin(ego_yaw_rad)
            y_local = -dx * math.sin(ego_yaw_rad) + dy * math.cos(ego_yaw_rad)
            # 车辆在侧面：前后 -4 到 4 米内，左右 1.5 到 4.0 米内
            if -4.0 < x_local < 4.0 and 1.5 < abs(y_local) < 4.0:
                # 【新增】过滤静止车辆（如路边停车），只对绝对速度 > 1.0m/s 的动态来车报警
                obs_speed = math.hypot(obs.get('vx', 0.0), obs.get('vy', 0.0))
                if obs_speed > 1.0:
                    blind_spot_active = True
                    break

        self.last_frame_time = (time.time() - tick_start_time) * 1000.0

        hud_kwargs = {
            'detections': fused_detections,
            'trajectory': [],  # 配合你刚才隐藏黄色线条的方法二，保持空列表
            'camera_transform': self.ego.get_transform(),
            'weather_name': self.current_weather,
            'ego_speed': round(ego_speed_ms * 3.6, 1),
            'target_speed': round(self.long_ctrl.target_speed * 3.6, 1),
            'aeb_active': is_aeb,  # 绑定综合防撞状态
            'light_state': light_state,
            'light_distance': light_dist,
            'collision_alert': self.collision_listener.active,
            'blind_spot_active': blind_spot_active,
            'rear_vehicle_warning': rear_vehicle_warning,
            'rear_vehicle_distance': rear_vehicle_distance,
            'yolo_time': getattr(self.detector, 'last_inference_time', 0.0),
            'frame_time': getattr(self, 'last_frame_time', 0.0)
        }
        if 'traj_xy' in dir():
            hud_kwargs['trajectory'] = []
        self.dashboard.render(**hud_kwargs)


# =========================================================================
        # 状态提示刷新（带自定义持续时间与优先级锁的动态计时器）
        # =========================================================================
        # 1. 动态安全初始化状态变量（防止变量未定义报错）
        if not hasattr(self, '_status_timer'):
            self._status_timer = 0.0
            self._status_priority = 0  # 0:常规, 1:普通警告, 2:高危错误

        # 2. 状态倒计时核心（按固定同步步长 0.05 秒顺延递减）
        if self._status_timer > 0:
            self._status_timer -= 0.05
            if self._status_timer <= 0:
                self._status_priority = 0  # 锁定期结束，释放优先级限制

        # 3. 收集当前帧检测到的即时事件属性
        frame_msg = None
        frame_level = 'info'
        frame_priority = 0
        frame_duration = 0.0  # 单位：秒

        if is_aeb:
            frame_msg = "AEB TRIGGERED!"
            frame_level = 'error'
            frame_priority = 2
            frame_duration = 2.0   # 【在此处修改持续时间】：红灯急刹强制在屏幕维持 2.0 秒
        elif takeover_recommended:
            frame_msg = "Obstacle Blocked: Takeover Recommended!"
            frame_level = 'error'
            frame_priority = 2
            frame_duration = 2.0
        elif global_radar_override == 1:
            frame_msg = "Side Barrier Warning: Slowing down"
            frame_level = 'warning'
            frame_priority = 1
            frame_duration = self.config.get('gui', {}).get('warnings', {}).get('side_barrier_duration_s', 1.2)
        elif self.collision_listener.active:
            frame_msg = "COLLISION DETECTED!"
            frame_level = 'error'
            frame_priority = 2
            frame_duration = self.config.get('gui', {}).get('warnings', {}).get('collision_duration_s', 3.0)
            self.collision_listener.collision_detected = False

        # 4. 控制台与 HUD 界面刷新决策树
        if frame_priority >= self._status_priority and frame_priority > 0:
            # 规则 A：如果新危险的级别大于或等于当前正在锁定的消息，则允许覆盖并刷新计时器
            # （例如：处于侧向警告时，若突然发生 AEB，AEB 作为高级别会立即无条件抢占屏幕）
            self._status_priority = frame_priority
            self._status_timer = frame_duration
            self.dashboard.update_status(frame_msg, frame_level)
            
        elif self._status_timer <= 0:
            # 规则 B：只有当所有危险警告的持续时间全部倒计时归零后，才允许恢复默认常规模式状态文本
            if self.mode == self.MODE_NOA:
                self.dashboard.update_status(f"Mode: NOA | Frame #{self.frame_count}", 'info')
            elif self.mode == "MANUAL":
                self.dashboard.update_status("Mode: MANUAL | Keyboard Control Active", 'info')
            elif self.mode == self.MODE_STANDBY:
                self.dashboard.update_status("Mode: STANDBY | System Ready, Press P to start NOA", 'info')


        # FPS 运行效率监控
        frame_dt = 1.0 / self.frame_count if self.frame_count > 0 else 0
        if frame_dt > 0.055:
            self.dashboard.update_status(f"[WARN] Slow tick: {(frame_dt*1000):.0f}ms", 'warning')


        # FPS warning
        frame_dt = 1.0 / self.frame_count if self.frame_count > 0 else 0
        if frame_dt > 0.055:
            self.dashboard.update_status(f"[WARN] Slow tick: {(frame_dt*1000):.0f}ms", 'warning')
        elif self.mode == self.MODE_NOA:
            self.dashboard.update_status(f"Mode: {self.mode} | Frame #{self.frame_count}", 'info')

        # Spectator camera control (CarlaUE4 window)
        if self.world and getattr(self, 'ego', None):
            try:
                ego_transform = self.ego.get_transform()
                spectator = self.world.get_spectator()
                if self.birdseye_enabled:
                    bev_h = self.config.get('gui', {}).get('birdseye_height', 50.0)
                    spectator_transform = carla.Transform(
                        carla.Location(
                            x=ego_transform.location.x,
                            y=ego_transform.location.y,
                            z=bev_h
                        ),
                        carla.Rotation(pitch=-90.0)
                    )
                else:
                    fw = ego_transform.get_forward_vector()
                    cam_loc = carla.Location(
                        x=ego_transform.location.x - fw.x * 12.0,
                        y=ego_transform.location.y - fw.y * 12.0,
                        z=ego_transform.location.z + 15.0
                    )
                    cam_rot = carla.Rotation(pitch=-50.0, yaw=ego_transform.rotation.yaw)
                    spectator_transform = carla.Transform(cam_loc, cam_rot)
                spectator.set_transform(spectator_transform)
            except Exception as e:
                pass

        # Refresh path points periodically
        current_time = time.time() - self.start_time
        if self.global_waypoints:
            if current_time - self.last_path_draw_time >= 1.0:
                self.last_path_draw_time = current_time
                try:
                    # Draw all path points in blue
                    for w in self.global_waypoints:
                        self.world.debug.draw_point(
                            w.transform.location + carla.Location(z=0.2), 
                            size=0.08, 
                            color=carla.Color(0, 0, 255), 
                            life_time=1.2)
                    
                    # Draw start point in green (larger and more visible)
                    start_wp = self.global_waypoints[0]
                    self.world.debug.draw_point(
                        start_wp.transform.location + carla.Location(z=0.3),
                        size=0.25,
                        color=carla.Color(0, 255, 0),
                        life_time=1.2)
                    # Draw start label
                    self.world.debug.draw_string(
                        start_wp.transform.location + carla.Location(z=1.0),
                        "START",
                        draw_shadow=False,
                        color=carla.Color(0, 255, 0),
                        life_time=1.2)
                    
                    # Draw end point in red (larger and more visible)
                    end_wp = self.global_waypoints[-1]
                    self.world.debug.draw_point(
                        end_wp.transform.location + carla.Location(z=0.3),
                        size=0.25,
                        color=carla.Color(255, 0, 0),
                        life_time=1.2)
                    # Draw end label
                    self.world.debug.draw_string(
                        end_wp.transform.location + carla.Location(z=1.0),
                        "GOAL",
                        draw_shadow=False,
                        color=carla.Color(255, 0, 0),
                        life_time=1.2)
                    
                except Exception as e:
                    self.logger.debug(f"Path refresh error: {e}")
        
        # Draw ego vehicle position marker (always visible)
        if self.ego and self.world:
            try:
                ego_loc = self.ego.get_location()
                # Draw a large yellow sphere for ego position
                self.world.debug.draw_point(
                    ego_loc + carla.Location(z=0.5),
                    size=0.3,
                    color=carla.Color(255, 255, 0),
                    life_time=0.1)  # Short life time for real-time update
                # Draw "EGO" label
                self.world.debug.draw_string(
                    ego_loc + carla.Location(z=1.5),
                    "EGO",
                    draw_shadow=False,
                    color=carla.Color(255, 255, 0),
                    life_time=0.1)
            except Exception as e:
                self.logger.debug(f"Ego marker error: {e}")

    def _get_camera_image(self):
        """Get raw numpy array from latest camera frame."""
        if self.camera_obj and hasattr(self.camera_obj, 'surface') and self.camera_obj.surface:
            arr = pygame.surfarray.array3d(self.camera_obj.surface)
            return np.rot90(arr)[::-1]  # Flip to correct orientation
        return None

    def _plan_initial_route(self):
        """Plan route to a goal point ahead on the current road."""
        if not self.global_waypoints:
            wp = self.world.get_map().get_waypoint(self.ego.get_location())
            if wp is None:
                self.logger.warning("No waypoint found for ego location; cannot plan route.")
                return

            # 【核心修复3】：放弃原 200 米世界坐标系直线外推终点（该方式在曲率路段会引发 A* 疯狂绕路或切入建筑）
            # 直接通过车道原生拓扑的 `.next(ds)` 顺延机制向正前方平滑地无限采样延伸
            # 这种骨架拓展方式能够 100% 保证规划出的全局核心参考线完美平滑地处于当前行驶车道的正中心
            path = [wp]
            for _ in range(150):  # 以 2 米为步长，向前平滑延伸 300 米的完美拓扑路径
                nxt = path[-1].next(2.0)
                if not nxt:
                    break
                path.append(nxt[0])  # 锁定正前方唯一的延续车道
            self.global_waypoints = path

            # 仿真世界内可视化画出绿线
# 仿真世界内可视化画出蓝线
            try:
                for w in self.global_waypoints:
                    # 使用蓝色 (0, 0, 255) 绘制，杜绝红色对红绿灯视觉识别的干扰
                    self.world.debug.draw_point(
                        w.transform.location + carla.Location(z=0.2), 
                        size=0.08, color=carla.Color(0, 0, 255), life_time=5.0)
            except Exception:
                pass
            self.logger.info(f"Planned {len(self.global_waypoints)} waypoints flat lane-following route.")


    def _toggle_mode(self):
        if self.mode == self.MODE_STANDBY:
            self.mode = self.MODE_NOA
            self.global_waypoints.clear()
            self.wp_index = 0
            self.logger.info("=== Mode: NOA AUTOPILOT ===")
            self.dashboard.set_mode("NOA")
            self.dashboard.update_status("NOA Autopilot STARTED", 'info')
        elif self.mode == self.MODE_NOA:
            self.mode = self.MODE_MANUAL
            self.global_waypoints.clear()
            self.wp_index = 0
            self.logger.info("=== Mode: MANUAL (WASD) ===")
            self.dashboard.set_mode("MANUAL")
            self.dashboard.update_status("Manual Override ENGAGED", 'warning')
        elif self.mode == self.MODE_MANUAL:
            self.mode = self.MODE_NOA
            self.global_waypoints.clear()
            self.wp_index = 0
            self.logger.info("=== Mode: NOA AUTOPILOT ===")
            self.dashboard.set_mode("NOA")
            self.dashboard.update_status("NOA Autopilot STARTED", 'info')

    def _toggle_traffic(self):
        if not self.npc_mgr:
            return
        
        self.dashboard.traffic_active = not self.dashboard.traffic_active
        if self.dashboard.traffic_active:
            ego_trans = self.ego.get_transform() if self.ego else None
            max_vehicles = self.config.get('scenario', {}).get('npc', {}).get('max_vehicles', 30)
            max_walkers = self.config.get('scenario', {}).get('npc', {}).get('max_walkers', 20)
            
            try:
                tm = self.client.get_trafficmanager()
                tm.set_synchronous_mode(True)
            except Exception as e:
                self.logger.warning(f"Failed to set Traffic Manager to synchronous mode: {e}")

            self.npc_mgr.spawn_vehicles(count=max_vehicles, exclude_transform=ego_trans)
            self.npc_mgr.spawn_walkers(count=max_walkers)
            self.npc_mgr.set_autopilot(True)
            self.logger.info(f"Traffic flow spawned: {max_vehicles} vehicles and {max_walkers} walkers.")
            self.dashboard.update_status("Traffic flow spawned", 'info')
        else:
            self.npc_mgr.cleanup()
            self.logger.info("Traffic flow cleared.")
            self.dashboard.update_status("Traffic flow cleared", 'info')

    def _reset_world(self):
        """Reset world state without restarting CARLA."""
        self.logger.warning("World reset triggered...")
        if self.weather_mgr:
            self.weather_mgr.reset()
        if self.npc_mgr:
            self.npc_mgr.cleanup()
        if self.ego:
            self.ego.apply_control(carla.VehicleControl(brake=1.0))
            spawn_points = self.world.get_map().get_spawn_points()
            safe_spawns = [sp for sp in spawn_points if sp.location.distance(self.ego.get_location()) > 10]
            if safe_spawns:
                self.ego.set_transform(random.choice(safe_spawns))
                # 【核心修复1】：显式清空主车刚体线速度与角速度，彻底消除物理动量遗漏，防止重置后瞬间侧滑飞出
                self.ego.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
                self.ego.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
                
        self.global_waypoints.clear()
        self.long_ctrl.reset()
        self.frame_count = 0
        self.start_time = time.time()
        
        if self.dashboard:
            self.dashboard.traffic_active = False
        
        # 【核心修复2】：重置世界后，必须将控制状态平稳退回 STANDBY，防止油门骤发失控
        # 允许主车在原地完全静止物理稳定后，由使用者手动按 P 键平稳、再次闭环启动 NOA
        self.mode = self.MODE_STANDBY
        self.dashboard.set_mode("STANDBY")
        self.logger.info("World reset complete. Vehicle momentum cleared. System in STANDBY, press P to start.")

    def _apply_weather_index(self, idx):
        presets = list(self.weather_mgr.presets.keys())
        if 0 <= idx < len(presets):
            self.current_weather = presets[idx]
            self.weather_mgr.apply(self.current_weather)
            self.dashboard.update_status(f"Weather: {self.current_weather}", 'info')

    def _apply_manual(self, action):
        """Process manual keyboard input."""
        speed = self.config['control']['longitudinal']['acc']['target_speed_kmh'] / 3.6
        if action == 'manual_forward':
            self.ego.apply_control(carla.VehicleControl(throttle=0.6, steer=self.manual_steer))
        elif action == 'manual_brake':
            self.ego.apply_control(carla.VehicleControl(brake=0.8))
        elif action == 'manual_left':
            self.ego.apply_control(carla.VehicleControl(throttle=0.4, steer=-0.4))
        elif action == 'manual_right':
            self.ego.apply_control(carla.VehicleControl(throttle=0.4, steer=0.4))

    def shutdown(self):
        """Nuclear cleanup sequence to prevent CARLA UE4 server from freezing."""
        self.logger.info("Initiating nuclear shutdown sequence...")
        
        # ---------------------------------------------------------
        # 1. 解除 Traffic Manager (TM) 的幽灵同步锁 (极度关键)
        # ---------------------------------------------------------
        try:
            if self.client:
                tm = self.client.get_trafficmanager()
                tm.set_synchronous_mode(False)
                self.logger.info("Traffic Manager synchronous mode disabled.")
        except Exception as e:
            self.logger.warning(f"Failed to reset Traffic Manager: {e}")

        # ---------------------------------------------------------
        # 2. 斩断流数据回调
        # ---------------------------------------------------------
        try:
            if hasattr(self, 'camera') and getattr(self.camera, 'is_alive', False): self.camera.stop()
            if hasattr(self, 'radar') and getattr(self.radar, 'is_alive', False): self.radar.stop()
            if hasattr(self, 'camera_obj') and self.camera_obj: self.camera_obj.dashboard = None
        except Exception:
            pass

        # ---------------------------------------------------------
        # 3. 清理环境 NPC
        # ---------------------------------------------------------
        try:
            if getattr(self, 'npc_mgr', None):
                self.npc_mgr.cleanup()
        except Exception:
            pass

        # 4. 严格按照层级顺序销毁资产 (先传感器，最后主车)
        try:
            actors_to_destroy = []
            # 必须先收集挂载的传感器
            if hasattr(self, 'camera') and getattr(self.camera, 'is_alive', False): actors_to_destroy.append(self.camera)
            if hasattr(self, 'radar') and getattr(self.radar, 'is_alive', False): actors_to_destroy.append(self.radar)
            if hasattr(self, 'col_sensor') and getattr(self.col_sensor, 'is_alive', False): actors_to_destroy.append(self.col_sensor)
            # 主车压轴
            if getattr(self, 'ego', None) and getattr(self.ego, 'is_alive', False):
                self.ego.apply_control(carla.VehicleControl(brake=1.0, throttle=0.0))
                actors_to_destroy.append(self.ego)
                
            if actors_to_destroy:
                self.logger.info(f"Destroying {len(actors_to_destroy)} actors in strict order...")
                self.client.apply_batch_sync([carla.command.DestroyActor(a) for a in actors_to_destroy])
            
            # 在同步模式下空转一帧，彻底清空 UE4 垃圾回收池
            if self.world and self.world.get_settings().synchronous_mode:
                self.world.tick()
        except Exception as e:
            self.logger.error(f"Error during actor destruction: {e}")

        # ---------------------------------------------------------
        # 5. 暴力重置世界引擎参数
        # ---------------------------------------------------------
        try:
            if self.world:
                settings = self.world.get_settings()
                settings.synchronous_mode = False     # 关同步
                settings.fixed_delta_seconds = None   # 关固定步长
                settings.substepping = False          # 关子步进 (核心破局点)
                self.world.apply_settings(settings)
                self.logger.info("World engine restored to full asynchronous state.")
                
                # 给网络 Socket 留一点时间把设置包发过去
                time.sleep(0.3)
        except Exception as e:
            self.logger.error(f"Error resetting world settings: {e}")

        # ---------------------------------------------------------
        # 6. 本地资源收尾
        # ---------------------------------------------------------
        try:
            if getattr(self, 'recorder', None): self.recorder.save()
        except Exception:
            pass
        finally:
            if getattr(self, 'dashboard', None): self.dashboard.shutdown()
            self.logger.info("Goodbye.")


def main():
    print("=" * 60)
    print("  CARLA NOA Control Console")
    print("  Navigate-on-Autopilot Verification System")
    print("=" * 60)
    print("\nControls:")
    print("  [P]          Toggle NOA / Manual mode")
    print("  [1]-[5]      Switch weather (sunny/rainy/dusk/night/foggy)")
    print("  [W/A/S/D]    Manual steering override")
    print("  [R]          Reset world state")
    print("  [Q]/ESC      Quit")
    print("-" * 60)

    try:
        app = CARLANOAApp()
        app.run()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print(f"\n[FATAL] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
