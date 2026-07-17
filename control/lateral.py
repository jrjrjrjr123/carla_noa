#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CARLA NOA - Control Subsystem: Lateral Control (Stanley / PurePursuit)"""

import math
import numpy as np


class LateralController:
    """Stanley or Pure Pursuit lateral controller."""

    def __init__(self, config):
        self.algorithm = config.get('algorithm', 'stanley')
        stanley_cfg = config.get('stanley', {})
        self.k_gain = stanley_cfg.get('k_gain', 2.5)
        self.max_steer = stanley_cfg.get('max_steer', 1.0)

        pp_cfg = config.get('pure_pursuit', {})
        self.lookahead = pp_cfg.get('lookahead_distance', 5.0)
        self.wheelbase = pp_cfg.get('wheelbase', 2.7)

        self.max_lateral_error = config.get('max_lateral_error', 0.1)

    def step(self, ego_state, waypoints, lane_lock=None):
        """
        Compute steering command.
        Args:
            ego_state: dict with x, y, yaw, speed
            waypoints: list of carla.Waypoint or dicts with x, y, yaw
        Returns:
            float: steer in [-1, 1]
        """
        if lane_lock is not None and len(lane_lock) > 0:
            waypoints = lane_lock  # ⭐强制切换目标车道中心线

        if not waypoints:
            return 0.0

        if self.algorithm == 'pure_pursuit':
            return self._pure_pursuit(ego_state, waypoints)
        else:
            return self._stanley(ego_state, waypoints)

    def _stanley(self, ego_state, waypoints):
        """Stanley controller: cross-track error + heading error.
        
        Standard Stanley formula: steer = heading_error + cross_track_term
        Where cross_track_term = atan2(k * cross_track_error, speed)
        
        In CARLA:
        - steer < 0 = turn LEFT (counter-clockwise)
        - steer > 0 = turn RIGHT (clockwise)
        
        The cross-track error is positive when the vehicle is to the RIGHT of the path,
        which means we need to turn LEFT (negative steer correction).
        """
        x, y, yaw, speed = ego_state['x'], ego_state['y'], ego_state['yaw'], ego_state['speed']

        front_x = x + self.wheelbase * math.cos(yaw)
        front_y = y + self.wheelbase * math.sin(yaw)

        best_dist = float('inf')
        best_idx = 0
        best_wp = None
        for i, wp in enumerate(waypoints):
            if isinstance(wp, dict):
                wx, wy = wp.get('x', 0.0), wp.get('y', 0.0)
            else:
                loc = wp.transform.location if hasattr(wp, 'transform') else wp
                wx, wy = loc.x, loc.y
            dist = math.hypot(front_x - wx, front_y - wy)
            if dist < best_dist:
                best_dist = dist
                best_idx = i
                best_wp = wp

        if best_wp is None:
            return 0.0

        if isinstance(best_wp, dict):
            wp_yaw = best_wp.get('yaw', 0.0)
            wp_x, wp_y = best_wp.get('x', 0.0), best_wp.get('y', 0.0)
        else:
            wp_transform = best_wp.transform if hasattr(best_wp, 'transform') else best_wp
            wp_yaw = math.radians(wp_transform.rotation.yaw) if hasattr(wp_transform, 'rotation') else 0
            wp_x, wp_y = wp_transform.location.x, wp_transform.location.y

        # 使用向量叉乘法计算有符号横向误差（比投影法更稳健）
        # 路点切线方向向量
        path_dx = math.cos(wp_yaw)
        path_dy = math.sin(wp_yaw)
        # 从路点到前轮的向量
        err_dx = front_x - wp_x
        err_dy = front_y - wp_y
        # 叉乘的 z 分量：正 → 车在路点右侧，需向左打方向
        cross_track = path_dx * err_dy - path_dy * err_dx
        cross_track = max(-5.0, min(5.0, cross_track))

        heading_error = wp_yaw - yaw
        heading_error = math.atan2(math.sin(heading_error), math.cos(heading_error))

        # [NEW] 动态 K_gain：低速时随速度线性降低，防止过调制引发的画龙震荡
        if speed < 5.0:
            dynamic_k_gain = max(0.8, self.k_gain * (speed / 5.0))
        else:
            dynamic_k_gain = self.k_gain

        cross_term = math.atan2(dynamic_k_gain * cross_track, max(speed, 1.0))

        # STANDARD STANLEY FORMULA: steer = heading_error + cross_term
        # If vehicle is to the RIGHT of path (cross_track > 0), cross_term > 0
        # In CARLA, positive steer means turn RIGHT, negative means turn LEFT
        # So if vehicle is RIGHT of path, we need to turn LEFT (negative steer)
        # Therefore: steer = heading_error - cross_term
        # 
        # Actually, let's verify the signs:
        # - cross_track > 0 means vehicle is RIGHT of path
        # - We need to turn LEFT to get back to center
        # - In CARLA, LEFT turn = negative steer
        # - cross_term = atan2(k * cross_track, speed) > 0 when cross_track > 0
        # - So steer = heading_error - cross_term gives negative correction for RIGHT deviation
        steer = heading_error - cross_term

        steer = max(-self.max_steer, min(self.max_steer, steer))

        # [NEW] 转向输出低通滤波 (一阶)
        alpha = 0.5
        self._prev_steer = getattr(self, '_prev_steer', 0.0)
        steer = alpha * steer + (1 - alpha) * self._prev_steer
        self._prev_steer = steer

        return round(steer, 4)
    

    def _pure_pursuit(self, ego_state, waypoints):
        """Pure Pursuit controller."""
        x, y, yaw, speed = ego_state['x'], ego_state['y'], ego_state['yaw'], ego_state['speed']

        # 动态 Lookahead：根据车速自适应调整前瞻距离，保证高速换道平滑，低速不画龙
        dynamic_lookahead = max(5.0, min(20.0, speed * 1.5))

        rear_x = x - self.wheelbase / 2.0 * math.cos(yaw)
        rear_y = y - self.wheelbase / 2.0 * math.sin(yaw)

        target = None
        for wp in waypoints:
            # 兼容字典类型 (traj_xy) 和 CARLA Waypoint
            if isinstance(wp, dict):
                wx, wy = wp.get('x', 0.0), wp.get('y', 0.0)
            else:
                loc = wp.transform.location if hasattr(wp, 'transform') else wp
                wx, wy = loc.x, loc.y
            dist = np.sqrt((rear_x - wx)**2 + (rear_y - wy)**2)
            if dist >= dynamic_lookahead:
                target = (wx, wy)
                break

        if target is None and waypoints:
            last = waypoints[-1]
            if isinstance(last, dict):
                target = (last.get('x', 0.0), last.get('y', 0.0))
            else:
                loc = last.transform.location if hasattr(last, 'transform') else last
                target = (loc.x, loc.y)

        if target is None:
            return 0.0

        dx, dy = target[0] - rear_x, target[1] - rear_y
        local_x = dx * math.cos(yaw) + dy * math.sin(yaw)
        local_y = -dx * math.sin(yaw) + dy * math.cos(yaw)

        if local_x <= 0:
            return 0.0

        # Calculate actual distance to the target point
        L = np.sqrt(local_x**2 + local_y**2)
        curvature = 2.0 * local_y / (L ** 2)
        steer = math.atan(self.wheelbase * curvature)
        steer = max(-self.max_steer, min(self.max_steer, steer))

        return round(steer, 4)