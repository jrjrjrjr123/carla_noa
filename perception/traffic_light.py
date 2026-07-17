#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# pyright: reportOptionalMemberAccess=false
"""CARLA NOA - Perception Subsystem: Traffic Light Detection

Primary: CARLA native API (vehicle.is_at_traffic_light / get_traffic_light_state)
         following rabbit5_traffic_light.py pattern.
Fallback: HSV colour‑based computer vision on camera image.
"""

import math
import numpy as np
import cv2
import carla


class TrafficLightDetector:
    """Traffic light detection: CARLA native API + CV fallback."""

    def __init__(self, config):
        self.config = config
        self.roi_y_ratio = config.get('roi_y_ratio', 0.5)
        self.min_red_ratio = config.get('min_red_ratio', 0.02)
        self.min_green_ratio = config.get('min_green_ratio', 0.02)
        self.detection_range = config.get('detection_range', 50.0)

    # ------------------------------------------------------------------
    # Primary: CARLA native API  (rabbit5 pattern)
    # ------------------------------------------------------------------
    def detect_native(self, ego_vehicle):
        """
        Detect traffic light state via CARLA's built‑in API.

        Reference: rabbit5_traffic_light.py  lines 71‑86
          - ego.is_at_traffic_light()
          - ego.get_traffic_light_state()
          - Compares against carla.TrafficLightState.Red / Yellow

        Extended: proactive lookahead when is_at_traffic_light() returns False.
        Searches for traffic lights affecting the ego lane within detection_range.

        Args:
            ego_vehicle: carla.Vehicle (the ego actor)
        Returns:
            dict: {state, confidence, distance, at_traffic_light}
        """
        state_map = {
            carla.TrafficLightState.Red: 'red',
            carla.TrafficLightState.Yellow: 'yellow',
            carla.TrafficLightState.Green: 'green',
        }

        try:
            if ego_vehicle.is_at_traffic_light():
                state = ego_vehicle.get_traffic_light_state()
                
                tl = ego_vehicle.get_traffic_light()
                dist = 0.0
                if tl is not None:
                    ego_loc = ego_vehicle.get_location()
                    wps = tl.get_stop_waypoints()
                    if wps:
                        dist = min(ego_loc.distance(wp.transform.location) for wp in wps)
                    else:
                        dist = ego_loc.distance(tl.get_transform().location)
                        
                return {
                    'state': state_map.get(state, 'unknown'),
                    'confidence': 1.0,   # deterministic from simulator
                    'distance': dist,
                    'at_traffic_light': True
                }
        except Exception:
            pass

        # 主动前瞻：当 is_at_traffic_light() 尚未触发时，沿路点链前向搜索交通灯
        # 使用停止线航向匹配替代纯 road_id 比较，解决路口 road_id 切换漏检问题
        try:
            world = ego_vehicle.get_world()
            ego_loc = ego_vehicle.get_location()
            ego_transform = ego_vehicle.get_transform()
            ego_fwd = ego_transform.get_forward_vector()
            ego_yaw = math.atan2(ego_fwd.y, ego_fwd.x)
            carla_map = world.get_map()
            ego_wp = carla_map.get_waypoint(ego_loc)

            if ego_wp is not None:
                traffic_lights = world.get_actors().filter('traffic.traffic_light')
                best_stop_dist = self.detection_range
                best_state = None
                best_ret_dist = -1.0

                for tl in traffic_lights:
                    tl_loc = tl.get_transform().location
                    dist_to_tl = ego_loc.distance(tl_loc)
                    if dist_to_tl > self.detection_range:
                        continue

                    # 修复：移除对红绿灯柱子位置(tl_loc)的前方判定，因为柱子经常位于停止线后方或侧方
                    # 只有当停止线本身位于自车前方时，才认为该红绿灯有效
                    
                    stop_wps = tl.get_stop_waypoints()
                    affects_ego = False
                    stop_line_dist = dist_to_tl

                    for swp in stop_wps:
                        swp_loc = swp.transform.location
                        swp_dist = ego_loc.distance(swp_loc)
                        if swp_dist > self.detection_range:
                            continue
                            
                        # 核心修复：无论是方法1还是方法2，停止线都必须在自车前方
                        swp_dx = swp_loc.x - ego_loc.x
                        swp_dy = swp_loc.y - ego_loc.y
                        swp_dot = swp_dx * ego_fwd.x + swp_dy * ego_fwd.y
                        if swp_dot <= 0:
                            continue  # 停止线在身后，跳过

                        # 方法 1: 同 road_id + lane_id 精确匹配
                        if swp.road_id == ego_wp.road_id and swp.lane_id == ego_wp.lane_id:
                            affects_ego = True
                            stop_line_dist = swp_dist
                            break

                        # 方法 2: 路口 road_id 切换时，检查停止线是否在前方且航向一致
                        # 停止线与 ego 航向夹角必须 < 45° 才认为属于同方向车道
                        swp_yaw = math.radians(swp.transform.rotation.yaw)
                        heading_diff = abs(math.atan2(
                            math.sin(swp_yaw - ego_yaw),
                            math.cos(swp_yaw - ego_yaw)))
                        if heading_diff < math.radians(45):
                            affects_ego = True
                            stop_line_dist = swp_dist
                            break

                    if affects_ego and stop_line_dist < best_stop_dist:
                        best_stop_dist = stop_line_dist
                        tl_state = tl.get_state()
                        best_state = state_map.get(tl_state, 'unknown')
                        best_ret_dist = stop_line_dist

                # 只要找到了影响 ego 的交通灯，无论红/黄/绿都返回（调用方自行判断）
                if best_state is not None:
                    return {
                        'state': best_state,
                        'confidence': 0.95,
                        'distance': best_ret_dist,
                        'at_traffic_light': True
                    }
        except Exception:
            pass

        return {
            'state': 'unknown',
            'confidence': 0.0,
            'distance': -1.0,
            'at_traffic_light': False
        }

    # ------------------------------------------------------------------
    # Fallback: HSV computer vision  (original implementation)
    # ------------------------------------------------------------------
    def detect(self, image):
        """
        Detect traffic light state from RGB image using colour analysis.
        Args:
            image: numpy array (H, W, 3) RGB
        Returns:
            dict: {'state': str, 'confidence': float, 'distance': float}
        """
        if image is None or image.size == 0:
            return {'state': 'unknown', 'confidence': 0.0, 'distance': -1.0}

        h, w = image.shape[:2]
        roi_y = int(h * self.roi_y_ratio)
        roi = image[:roi_y, :]

        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)

        # Red light detection (发光红)
        red_mask1 = cv2.inRange(hsv, np.array([0, 100, 220]), np.array([10, 255, 255]))
        red_mask2 = cv2.inRange(hsv, np.array([160, 100, 220]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)

        # Green light detection (发光绿，收紧 Hue 范围排除绿树干扰)
        green_mask = cv2.inRange(hsv, np.array([40, 100, 220]), np.array([90, 255, 255]))

        # Yellow light detection (发光黄 - 极度严格，彻底排除黄色金属外壳)
        yellow_mask = cv2.inRange(hsv, np.array([20, 150, 245]), np.array([35, 255, 255]))

        red_pixels = np.sum(red_mask > 0)
        green_pixels = np.sum(green_mask > 0)
        yellow_pixels = np.sum(yellow_mask > 0)

        total_pixels = roi.shape[0] * roi.shape[1]
        red_ratio = red_pixels / total_pixels
        green_ratio = green_pixels / total_pixels
        yellow_ratio = yellow_pixels / total_pixels

        # Determine state
        if red_ratio > self.min_red_ratio and red_ratio > green_ratio and red_ratio > yellow_ratio:
            return {
                'state': 'red',
                'confidence': min(red_ratio * 50, 1.0),
                'distance': self._estimate_distance(red_mask)
            }
        elif green_ratio > self.min_green_ratio and green_ratio > red_ratio and green_ratio > yellow_ratio:
            return {
                'state': 'green',
                'confidence': min(green_ratio * 50, 1.0),
                'distance': self._estimate_distance(green_mask)
            }
        elif yellow_ratio > self.min_green_ratio and yellow_ratio > red_ratio and yellow_ratio > green_ratio:
            return {
                'state': 'yellow',
                'confidence': min(yellow_ratio * 50, 1.0),
                'distance': self._estimate_distance(yellow_mask)
            }

        return {'state': 'unknown', 'confidence': 0.0, 'distance': -1.0}

    def _estimate_distance(self, mask):
        """Estimate distance to traffic light based on apparent size."""
        pixels = np.sum(mask > 0)
        if pixels == 0:
            return -1.0
        return max(5.0, min(50.0, 1000.0 / np.sqrt(pixels + 1)))
