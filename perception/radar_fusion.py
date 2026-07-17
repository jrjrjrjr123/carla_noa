#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CARLA NOA - Perception Subsystem: Radar Fusion (Kalman Filter)"""

import numpy as np


class KalmanTracker:
    """Kalman filter for tracking a single object with radar+visual fusion."""

    def __init__(self, process_noise=0.01, measurement_noise=0.1):
        # State: [x, y, vx, vy]
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise
        self.initialized = False

    def predict(self):
        return self.kf.predict()

    def update(self, measurement):
        if not self.initialized:
            self.kf.statePost = np.array([[measurement[0]], [measurement[1]], [0], [0]], dtype=np.float32)
            self.initialized = True
            return self.kf.statePost
        return self.kf.correct(np.array(measurement, dtype=np.float32))


import cv2


class RadarFusion:
    """Fuses YOLO visual detections with CARLA radar data using Kalman filters."""

    def __init__(self, config):
        self.process_noise = config.get('process_noise', 0.01)
        self.measurement_noise = config.get('measurement_noise', 0.1)
        self.trackers = {}  # obj_id -> KalmanTracker
        self.next_id = 0
        self.max_age = config.get('max_age', 5)
        self.min_hits = config.get('min_hits', 3)
        self.iou_threshold = config.get('iou_threshold', 0.3)
        self.ages = {}
        self.hits = {}

    def reset(self):
        """场景切换时清除所有跟踪器和航迹"""
        self.trackers = {}
        self.next_id = 0
        self.ages = {}
        self.hits = {}

    def update(self, visual_detections, radar_data, ego_transform):
        """
        融合视觉检测与雷达点云（基于方位角高精度关联）
        """
        radar_points = []
        if radar_data:
            for det in radar_data:
                world_x = ego_transform.location.x + det.depth * np.cos(np.radians(ego_transform.rotation.yaw + det.azimuth))
                world_y = ego_transform.location.y + det.depth * np.sin(np.radians(ego_transform.rotation.yaw + det.azimuth))
                if abs(det.altitude) < 2.0:
                    radar_points.append({
                        'x': world_x, 'y': world_y,
                        'vx': det.velocity * np.cos(np.radians(ego_transform.rotation.yaw + det.azimuth)),
                        'vy': det.velocity * np.sin(np.radians(ego_transform.rotation.yaw + det.azimuth)),
                        'depth': det.depth,
                        'azimuth': det.azimuth  # 显式提取雷达相对方位角
                    })

        ego_loc = ego_transform.location

        # 匹配视觉检测与雷达点
        measurements = []
        matched_radar = set()
        for vdet in visual_detections:
            # 提取 YOLO 边界框中心像素
            bbox = vdet.get('bbox', [400, 300, 400, 300])
            cx = (bbox[0] + bbox[2]) / 2.0
            # 根据相机 FOV (90度) 与图像宽度 (800像素) 估算目标的真实方位角
            visual_azimuth = (cx - 400.0) / 400.0 * 45.0

            best_r = None
            best_angle_diff = float('inf')
            
            # 基于方位角角度差进行精准匹配关联
            for ri, rpt in enumerate(radar_points):
                if ri in matched_radar:
                    continue
                angle_diff = abs(visual_azimuth - rpt.get('azimuth', 0.0))
                if angle_diff < best_angle_diff:
                    best_angle_diff = angle_diff
                    best_r = (ri, rpt)

            # 【大车宽容匹配修复】：大车的雷达回波往往在边角，导致与视觉中心严重偏离
            is_large_vehicle = vdet.get('class_name') in ['truck', 'bus', 'train']
            is_wide_bbox = (bbox[2] - bbox[0]) > 150  # 近距离大目标
            match_threshold = 28.0 if (is_large_vehicle or is_wide_bbox) else 12.0

            if best_r and best_angle_diff < match_threshold:
                ri, rpt = best_r
                matched_radar.add(ri)
                measurements.append({
                    'x': rpt['x'], 'y': rpt['y'],
                    'vx': rpt['vx'], 'vy': rpt['vy'],
                    'class_name': vdet['class_name'],
                    'confidence': vdet['confidence'],
                    'has_radar': True
                })
            else:
                # 【核心修复】：对于夜间纯视觉未匹配目标，沿其视线偏置角赋予 80 米的安全初始距离
                # 既保持后台卡尔曼平滑追踪，又绝对不会由于“空间瞬移”误触发近距离的 AEB 紧急制动
                default_depth = 80.0
                world_x = ego_loc.x + default_depth * np.cos(np.radians(ego_transform.rotation.yaw + visual_azimuth))
                world_y = ego_loc.y + default_depth * np.sin(np.radians(ego_transform.rotation.yaw + visual_azimuth))
                measurements.append({
                    'x': world_x, 'y': world_y,
                    'vx': 0, 'vy': 0,
                    'class_name': vdet['class_name'],
                    'confidence': vdet['confidence'],
                    'has_radar': False
                })

        # 更新卡尔曼跟踪器
        fused_objects = []
        for m in measurements:
            tid = self._associate(m)
            if tid is None:
                tid = self.next_id
                self.next_id += 1
                self.trackers[tid] = KalmanTracker(self.process_noise, self.measurement_noise)
                self.ages[tid] = 0
                self.hits[tid] = 0

            state = self.trackers[tid].update([m['x'], m['y']])
            sx = float(state[0])
            sy = float(state[1])
            
            # 【修复虚假速度】如果匹配到了雷达，强制使用雷达无延迟的多普勒速度
            # 否则，退回使用卡尔曼滤波器（基于边框位移）计算的平滑速度
            if not hasattr(self, 'last_radar_vel'):
                self.last_radar_vel = {}
                
            if m.get('has_radar', False):
                svx = float(m['vx'])
                svy = float(m['vy'])
                self.last_radar_vel[tid] = (svx, svy)
            else:
                # 【盲区锁定修复】如果在硬件盲区内丢失了雷达，强制沿用最后一帧有效的雷达速度，
                # 拒绝接受因视角边缘透视畸变引发的卡尔曼虚假高速度！
                if tid in self.last_radar_vel:
                    svx, svy = self.last_radar_vel[tid]
                else:
                    svx = float(state[2])
                    svy = float(state[3])
            self.hits[tid] += 1

            # 【鬼探头专项优化】：弱势群体 0 延迟，汽车极速追踪
            dynamic_min_hits = 1 if m['class_name'] in ('person', 'bicycle', 'motorcycle') else (2 if m['class_name'] in ('car', 'van') else self.min_hits)
            
            if self.hits[tid] >= dynamic_min_hits:
                dist = np.sqrt((sx - ego_loc.x)**2 + (sy - ego_loc.y)**2)
                speed = np.sqrt(svx**2 + svy**2)
                ttc = dist / speed if speed > 0.5 else float('inf')
                fused_objects.append({
                    'id': tid, 'x': sx, 'y': sy,
                    'vx': svx, 'vy': svy,
                    'class_name': m['class_name'], 'distance': round(dist, 2),
                    'ttc': round(ttc, 2) if ttc < 999 else 999,
                    'confidence': m['confidence']
                })

        # 年轻度管理
        alive_ids = set()
        for m in measurements:
            tid = self._associate(m)
            if tid is not None:
                alive_ids.add(tid)
        for tid in list(self.trackers.keys()):
            if tid not in alive_ids:
                self.ages[tid] += 1
                if self.ages[tid] >= self.max_age:
                    del self.trackers[tid]
                    del self.ages[tid]
                    del self.hits[tid]
                    if hasattr(self, 'last_radar_vel') and tid in self.last_radar_vel:
                        del self.last_radar_vel[tid]

        return fused_objects

    def _associate(self, measurement):
        """Simple nearest-neighbor association."""
        best_id = None
        best_dist = float('inf')
        mx, my = measurement['x'], measurement['y']
        for tid, tracker in self.trackers.items():
            state = tracker.predict()
            sx = float(state[0])
            sy = float(state[1])
            dist = np.sqrt((sx - mx)**2 + (sy - my)**2)
            if dist < best_dist and dist < 10:
                best_dist = dist
                best_id = tid
        return best_id

    def inject_surround_radar(self, front_radar, left_radar, right_radar, front_left_radar, front_right_radar, rear_radar, ego_transform, carla_map, fused_detections):
        # Force Pyright analysis update for updated 9-parameter signature
        """
        Multi-Radar Obstacle Injection (Surround Safety Net)
        Fuses front, side and rear radars to provide full 360 coverage for MOBIL lane-change 
        and longitudinal collision avoidance, projecting them into world coordinates.
        """
        import math
        import carla
        
        all_radar_points = []
        # 1. Front radar (x=2.0, y=0.0, yaw=0)
        for det in front_radar:
            x_local = 2.0 + det.depth * math.cos(det.azimuth)
            y_local = 0.0 + det.depth * math.sin(det.azimuth)
            all_radar_points.append({'x': x_local, 'y': y_local, 'det': det, 'sensor': 'front'})
        
        # 2. Left side radar (x=0.0, y=-1.2, yaw=-90 deg)
        yaw_rad_l = math.radians(-90)
        for det in left_radar:
            az = det.azimuth + yaw_rad_l
            x_local = 0.0 + det.depth * math.cos(az)
            y_local = -1.2 + det.depth * math.sin(az)
            all_radar_points.append({'x': x_local, 'y': y_local, 'det': det, 'sensor': 'left'})
            
        # 3. Right side radar (x=0.0, y=1.2, yaw=90 deg)
        yaw_rad_r = math.radians(90)
        for det in right_radar:
            az = det.azimuth + yaw_rad_r
            x_local = 0.0 + det.depth * math.cos(az)
            y_local = 1.2 + det.depth * math.sin(az)
            all_radar_points.append({'x': x_local, 'y': y_local, 'det': det, 'sensor': 'right'})

        # 4. Front-Left radar (x=2.2, y=-1.0, yaw=-45 deg)
        yaw_rad_fl = math.radians(-45)
        for det in front_left_radar:
            az = det.azimuth + yaw_rad_fl
            x_local = 2.2 + det.depth * math.cos(az)
            y_local = -1.0 + det.depth * math.sin(az)
            all_radar_points.append({'x': x_local, 'y': y_local, 'det': det, 'sensor': 'front_left'})

        # 5. Front-Right radar (x=2.2, y=1.0, yaw=45 deg)
        yaw_rad_fr = math.radians(45)
        for det in front_right_radar:
            az = det.azimuth + yaw_rad_fr
            x_local = 2.2 + det.depth * math.cos(az)
            y_local = 1.0 + det.depth * math.sin(az)
            all_radar_points.append({'x': x_local, 'y': y_local, 'det': det, 'sensor': 'front_right'})

        # 6. Rear radar (x=-2.4, y=0.0, yaw=180 deg)
        yaw_rad_rear = math.radians(180)
        for det in rear_radar:
            az = det.azimuth + yaw_rad_rear
            x_local = -2.4 + det.depth * math.cos(az)
            y_local = 0.0 + det.depth * math.sin(az)
            all_radar_points.append({'x': x_local, 'y': y_local, 'det': det, 'sensor': 'rear'})

        if not all_radar_points:
            return

        ego_loc = ego_transform.location
        ego_yaw_rad = math.radians(ego_transform.rotation.yaw)
        cos_yaw = math.cos(ego_yaw_rad)
        sin_yaw = math.sin(ego_yaw_rad)
        
        # Optimize map calls by getting ego_wp once outside the loop
        ego_wp = None
        if carla_map:
            try:
                ego_wp = carla_map.get_waypoint(ego_loc)
            except Exception:
                pass

        for pt in all_radar_points:
            det = pt['det']
            # Filter ground clutter
            z_local = det.depth * math.sin(det.altitude)
            if z_local < -0.7:
                continue

            x_loc = pt['x']
            y_loc = pt['y']

            # Limit detection ranges to relevant planning areas
            # Front: up to 40m, Side/Rear: up to -15m back and 4.5m wide (adjacent lanes)
            if x_loc > 40.0 or x_loc < -15.0 or abs(y_loc) > 4.5:
                continue
                
            # 【核心修复 2】：缩小雷达的自车噪点过滤范围。
            # 车宽 1.9m，侧面表面在 y = 0.95m 左右。
            # 如果使用 1.0m，贴身超车时的旁车极易被当成噪点过滤掉（导致“突然致盲”并拉回撞车）。
            # 现改为 0.8m，完美保留超车时的旁车轮廓。
            if abs(x_loc) < 2.5 and abs(y_loc) < 0.8:
                continue

            # Convert to world coordinates
            world_x = ego_loc.x + x_loc * cos_yaw - y_loc * sin_yaw
            world_y = ego_loc.y + x_loc * sin_yaw + y_loc * cos_yaw

            # Filter off-road clutter and oncoming traffic to avoid false positives
            if carla_map and ego_wp:
                try:
                    # CRITICAL: Use project_to_road=False to discard radar reflections from walls/trees
                    obs_wp = carla_map.get_waypoint(
                        carla.Location(x=world_x, y=world_y, z=ego_loc.z), 
                        project_to_road=False, lane_type=carla.LaneType.Any
                    )
                    if not obs_wp:
                        continue  # Off-road static clutter (walls, guardrails)
                        
                    if obs_wp.road_id == ego_wp.road_id and obs_wp.lane_id * ego_wp.lane_id < 0:
                        continue  # Oncoming lane, do not inject
                except Exception:
                    pass

            # Check if already covered by an existing visual fused detection
            already_covered = False
            for fobj in fused_detections:
                fdx = fobj.get('x', 0) - world_x
                fdy = fobj.get('y', 0) - world_y
                if math.hypot(fdx, fdy) < 5.0:
                    already_covered = True
                    break

            if not already_covered:
                # Accurate velocity transformation based on sensor yaw
                if pt['sensor'] == 'front':
                    radar_vx = det.velocity * math.cos(det.azimuth)
                    radar_vy = det.velocity * math.sin(det.azimuth)
                elif pt['sensor'] == 'left':
                    radar_vx = det.velocity * math.cos(det.azimuth + yaw_rad_l)
                    radar_vy = det.velocity * math.sin(det.azimuth + yaw_rad_l)
                elif pt['sensor'] == 'right':
                    radar_vx = det.velocity * math.cos(det.azimuth + yaw_rad_r)
                    radar_vy = det.velocity * math.sin(det.azimuth + yaw_rad_r)
                elif pt['sensor'] == 'front_left':
                    radar_vx = det.velocity * math.cos(det.azimuth + yaw_rad_fl)
                    radar_vy = det.velocity * math.sin(det.azimuth + yaw_rad_fl)
                elif pt['sensor'] == 'front_right':
                    radar_vx = det.velocity * math.cos(det.azimuth + yaw_rad_fr)
                    radar_vy = det.velocity * math.sin(det.azimuth + yaw_rad_fr)
                else: # rear
                    radar_vx = det.velocity * math.cos(det.azimuth + yaw_rad_rear)
                    radar_vy = det.velocity * math.sin(det.azimuth + yaw_rad_rear)
                    
                # Rotate velocity to world frame
                vx_w = radar_vx * cos_yaw - radar_vy * sin_yaw
                vy_w = radar_vx * sin_yaw + radar_vy * cos_yaw
                rel_speed = abs(det.velocity)
                
                # For TTC calculation, we use actual depth to the sensor
                ttc_r = det.depth / rel_speed if rel_speed > 0.5 else 999.0
                fused_detections.append({
                    'id': -1,
                    'x': world_x, 'y': world_y,
                    'vx': vx_w, 'vy': vy_w,
                    'class_name': 'radar_object',
                    'distance': round(math.hypot(x_loc, y_loc), 2),
                    'ttc': round(ttc_r, 2) if ttc_r < 999 else 999,
                    'confidence': 0.5
                })