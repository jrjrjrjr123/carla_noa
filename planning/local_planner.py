#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# pyright: reportOptionalMemberAccess=false
"""CARLA NOA - Planning Subsystem: Local Dynamic Planner in Frenet Coordinates

Lane‑change feasibility now uses CARLA's native ``Waypoint.lane_change``
enum and ``get_right_lane()`` / ``get_left_lane()`` API, following the
pattern in rabbit8_lanechange.py and rabbit9_overtake_stationary.py.
"""

import math
import numpy as np
import carla

from agents.navigation.global_route_planner import GlobalRoutePlanner as CARLARoutePlanner
from agents.tools.misc import is_within_distance


class FrenetPlanner:
    """Local obstacle avoidance and lane‑change planner in Frenet frame."""

    def __init__(self, config, world=None):
        # Support either full planning config or just 'local' config sub-dict
        local_cfg = config.get('local', config) if 'local' in config else config
        
        # Vehicle dimensions and clearances for accurate bounding box collision checks
        self.ego_width = local_cfg.get('ego_width', 1.9)
        self.ego_length = local_cfg.get('ego_length', 4.7)
        self.obs_fallback_width = local_cfg.get('obs_fallback_width', 2.2)
        self.obs_fallback_length = local_cfg.get('obs_fallback_length', 4.7)
        self.safe_lat_clearance = local_cfg.get('safe_lat_clearance', 0.8)
        self.safe_lon_clearance = local_cfg.get('safe_lon_clearance', 1.0)
        
        self.time_horizon = local_cfg.get('time_horizon', 5.0)       # s
        self.dt = local_cfg.get('dt', 0.1)                           # s
        self.num_samples = local_cfg.get('num_samples', 5)
        self.max_speed = local_cfg.get('max_speed', 70.0) / 3.6      # -> m/s
        self.max_accel = local_cfg.get('max_accel', 3.0)
        self.max_jerk = local_cfg.get('max_jerk', 1.0)
        self.lateral_max_accel = local_cfg.get('lateral_max_accel', 2.0)
        self.blocked_lat_threshold = local_cfg.get('blocked_lat_threshold_m', 1.4)
        self.partially_blocked_lat_threshold = local_cfg.get('partially_blocked_lat_threshold_m', 2.0)
        self.b_comf = local_cfg.get('b_comf', 2.0)
        self.b_safe = local_cfg.get('b_safe', 3.0)
        self.a_th = local_cfg.get('a_th', 0.12)
        self.lat_threshold = local_cfg.get('lat_threshold', 1.5)
        self.lane_change = config.get('lane_change', {}) if 'lane_change' in config else config.get('local', {}).get('lane_change', {})

        # Re-plan / retry state for stubborn lane changes
        self._lane_change_fail_counts = {'left': 0, 'right': 0}
        self._lane_change_retry_until = {'left': 0.0, 'right': 0.0}
        self._last_plan_direction = None
        self._best_d_target = 0.0  # Best lateral offset chosen by planner (used by main.py)

        # 【新增】路径稳定性机制：防止 Town10 等城市环境下因雷达噪声导致频繁误变道
        self._blocked_ticks = 0              # 阻挡状态持续帧计数器
        self._blocked_threshold = 5           # 连续5帧(~0.25s)确认阻挡即触发变道
        self._last_plan_d = 0.0              # 上一帧规划器选择的横向偏移（用于一致性惩罚）

        # Overtake state tracking for complete overtake maneuver (change lane -> overtake -> return)
        self._overtaking = False          # Whether currently executing an overtake
        self._overtake_direction = None   # 'left' or 'right'
        self._overtake_start_s = 0.0      # Frenet s coordinate when overtake started
        self._overtake_target_s = 0.0     # Last known Frenet s of the overtake target (original lane)
        self._overtake_lost_count = 0     # Consecutive ticks where the overtake target was not detected
        self._overtake_return_threshold = 18.0  # Distance past target before returning (meters)
        self._overtake_lost_fallback_dist = 45.0  # Fallback: min distance from start when target is truly lost (meters)
        self._overtake_lost_max_ticks = 40  # Max ticks (~2s at 20FPS) to wait before fallback

        # CARLA world reference (used for native lane‑change queries)
        self.world = world
        self._grp = None  # lazy‑initialised GlobalRoutePlanner

    def reset(self):
        """场景切换时重置规划器状态（不改变变道/超车逻辑）"""
        self._best_d_target = 0.0
        self._blocked_ticks = 0
        self._last_plan_d = 0.0
        self._last_plan_direction = None
        self._lane_change_fail_counts = {'left': 0, 'right': 0}
        self._lane_change_retry_until = {'left': 0.0, 'right': 0.0}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def plan(self, ego_state, global_waypoints, obstacles):
        """
        Generate a local trajectory considering obstacles.

        Args:
            ego_state: dict with x, y, yaw, speed (m/s), s, d
            global_waypoints: list of carla.Waypoint (global reference)
            obstacles: list of dicts from RadarFusion.update()

        Returns:
            tuple: (best_trajectory_xy, target_speed_ms, lc_direction)
        """
        ego_s, ego_d = self._cartesian_to_frenet(
            ego_state['x'], ego_state['y'], global_waypoints)

        ego_state['s'] = ego_s
        ego_state['d'] = ego_d

        # Check if blocked and pre-compute obstacle Frenet coordinates
        is_blocked = False
        partially_blocked = False
        obs_frenet = []
        lead_obs_s = None  # Track the position of the lead obstacle for overtake logic
        lead_obs_speed = 0.0
        for obs in obstacles:
            obs_x, obs_y = obs.get('x', 0.0), obs.get('y', 0.0)
            obs_s, obs_d = self._cartesian_to_frenet(obs_x, obs_y, global_waypoints)
            abs_vx = ego_state.get('v_x', 0.0) + obs.get('vx', 0.0)
            abs_vy = ego_state.get('v_y', 0.0) + obs.get('vy', 0.0)
            abs_speed = math.hypot(abs_vx, abs_vy)

            obs_frenet.append({
                's': obs_s, 'd': obs_d,
                'x': obs_x, 'y': obs_y,
                'vx': obs.get('vx', 0.0),
                'vy': obs.get('vy', 0.0),
                'speed': abs_speed,
                'distance': obs.get('distance', 999),
                'ttc': obs.get('ttc', 999),
                'class_name': obs.get('class_name', ''),
                'predicted_intent': obs.get('predicted_intent', 'unknown')
            })
            # 【核心修复 v2】：为了防止“矫枉过正”导致不超车，我们细化 `obs_is_confirmed`。
            # 如果是纯雷达目标 (radar_object)，只要它的绝对速度 > 1.0 m/s，它就绝不是墙壁！
            # 这样就能利用雷达的稳定性，即使 YOLO 没看清，也能对移动的慢车发起超车。
            # 对于静止的物体（速度 < 1.0），我们依然严格要求必须是 YOLO 视觉确认的真实车辆（排除静止的墙壁回波）。
            
            is_radar_only = obs.get('class_name', '') == 'radar_object'
            obs_is_confirmed = (not is_radar_only) or (abs_speed > 1.0)
            
            # 【修复幽灵障碍物】“动静分离”阻挡阈值策略
            if abs_speed < 1.0:
                # 静态目标（路边停车）收缩阻挡阈值为 1.1m，避免把旁边车道的停车当成正前方的阻挡
                current_blocked_lat_threshold = min(1.1, self.blocked_lat_threshold)
            else:
                # 动态目标（行驶前车）保持宽裕阈值，以便及时发起变道超车
                current_blocked_lat_threshold = self.blocked_lat_threshold
            
            if obs_is_confirmed and obs_s > ego_s and (obs_s - ego_s) < 25.0 and abs(obs_d - ego_d) < current_blocked_lat_threshold:
                is_blocked = True
                lead_obs_s = obs_s  # Record the obstacle position for overtake return logic
                lead_obs_speed = obs_frenet[-1]['speed']
            elif obs_s > ego_s and (obs_s - ego_s) < 30.0 and abs(obs_d - ego_d) < self.partially_blocked_lat_threshold:
                partially_blocked = True

        # 【新增】阻挡状态时间滤波（Temporal Hysteresis）
        # 单帧的瞬时噪声不应触发变道——真实的前车阻挡会持续存在几十帧，
        # 而建筑物雷达回波、道路设施等假阳性通常只持续 1~3 帧。
        if is_blocked:
            self._blocked_ticks = min(self._blocked_ticks + 2, 30) # 快速上升
        else:
            self._blocked_ticks = max(self._blocked_ticks - 1, 0)  # 缓慢衰减以抵抗 YOLO 闪烁
        persistent_blocked = self._blocked_ticks >= self._blocked_threshold

        # Check speed threshold for normal overtaking (from config, lower default to 5.0 km/h to allow low-speed overtaking)
        min_speed_ms = self.lane_change.get('min_speed_kmh', 5.0) / 3.6
        ego_speed = ego_state['speed']

        # [NEW] AEB 紧急状态规划层熔断机制 & 对向来车感知
        emergency_lock = False
        oncoming_vehicle_present = False
        ego_yaw = ego_state.get('yaw', 0.0)
        ego_forward_x = math.cos(ego_yaw)
        ego_forward_y = math.sin(ego_yaw)
        
        for obs in obs_frenet:
            if obs['ttc'] < 1.0 and obs.get('distance', 99) < 10.0 and abs(obs['d'] - ego_d) < 1.5:
                emergency_lock = True
            
            # 判断是否在对向车道且在前方 60m 内
            if obs['d'] < -1.5 and obs['s'] > ego_s and (obs['s'] - ego_s) < 60.0:
                # 提取障碍物世界坐标系速度，投影到自车航向角
                obs_v_along_ego = obs.get('vx', 0.0) * ego_forward_x + obs.get('vy', 0.0) * ego_forward_y
                # 如果投影速度为较深负值，说明其正在迎面驶来
                if obs_v_along_ego < -2.0:
                    oncoming_vehicle_present = True

        self._oncoming_vehicle_present = oncoming_vehicle_present

        # Absolute candidates for target lateral offset (d=0 is center of lane)
        d_samples = [0.0]  
        
        # Add nudge samples to allow bypassing parked cars without full lane change
        if emergency_lock:
            # Moderate nudge-only: allow small offsets for emergency bypass
            for offset in [0.5, -0.5, 1.0, -1.0, 1.5, -1.5]:
                d_samples.append(offset)
            # Don't clear overtaking state — let AEB resolve, then resume
        else:
            for offset in [0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 2.5, -2.5]:
                d_samples.append(offset)
            
        now = __import__('time').time()
        if not hasattr(self, '_last_plan_time'):
            self._last_plan_time = now
        real_dt = max(0.01, now - self._last_plan_time)
        self._last_plan_time = now
        
        lc_direction = None

        # ============================================
        # Topological Lane Change Logic
        # ============================================
        # Check if lane change is needed and safe
        # 使用时间滤波后的阻挡状态，防止瞬时雷达噪声触发不必要的变道
        if persistent_blocked and (ego_speed >= min_speed_ms or (lead_obs_speed is not None and lead_obs_speed < 1.0)):
            # 【核心修复】：在 Town10 等城市地图中，十字路口的横穿车辆/对向车辆极易因弯道投影
            # 造成假的 is_blocked。为了安全，绝对禁止在十字路口内部或靠近路口时发起变道。
            in_junction = any(wp.is_junction for wp in global_waypoints[:12]) if global_waypoints else False
            if not in_junction:
                for direction, target_d in (('left', -3.5), ('right', 3.5)):
                    if now < self._lane_change_retry_until[direction]:
                        continue
                    if self._lane_change_possible(ego_state, global_waypoints, direction):
                        if self._mobil_lane_change_clear(obs_frenet, ego_s, ego_state['speed'], target_d):
                            lc_direction = direction
                            break
        
        # Expose blocked state to trajectory evaluator for nudge penalty scaling
        self._is_blocked_now = is_blocked
        
        # 抛弃旧的 -3.5 变道采样，因为变道是拓扑级的，global_waypoints 已经是目标车道！
        # 我们只需采样中心线附近的偏差，用于平滑回归和绕障。
        # 【修复】加入 ±1.5 采样，允许绕障偏移量覆盖斜停车辆（有效横向占 ~1.3m）
        if emergency_lock:
            d_samples = [0.0, 0.3, -0.3, 0.6, -0.6, 1.0, -1.0, 1.5, -1.5]
        else:
            d_samples = [0.0, 0.3, -0.3, 0.6, -0.6, 1.0, -1.0, 1.5, -1.5]
        
        candidates = []
        for d_target in d_samples:
            trajectory = self._generate_frenet_trajectory(
                ego_s, ego_d, ego_state['speed'], d_target, self.max_speed * 0.6, horizon=self.time_horizon)
            cost = self._evaluate_trajectory(trajectory, obs_frenet, global_waypoints, d_target, ego_d, persistent_blocked)
            candidates.append((trajectory, cost, d_target))

        if not candidates:
            # Fallback
            traj = self._generate_frenet_trajectory(ego_s, ego_d, ego_state['speed'], ego_d, 0.0, horizon=3.0)
            return traj, 0.0, lc_direction

        best = min(candidates, key=lambda c: c[1])
        traj, cost, d_target = best
        self._best_d_target = d_target  # Expose to main.py for local trajectory activation
        self._last_plan_d = d_target      # 【修复】记录本帧选择，供下一帧一致性惩罚使用
        self._ego_d = ego_d

        # 拓扑变道判定阈值：如果偏离中心超过 2.0 米，实际上已经完全跨入相邻车道。
        # 此时“将错就错”直接触发拓扑变道，更新全局导航线，防止越过障碍后发生致命的“一把方向拉回”。
        if lc_direction is None:
            if d_target >= 2.0:
                lc_direction = 'right'
                if not self._overtaking:
                    self._overtaking = True
                    self._overtake_direction = 'right'
                    self._overtake_start_s = ego_s
                    self._overtake_target_s = lead_obs_s if lead_obs_s is not None else ego_s + 10.0
                    self._overtake_target_speed = lead_obs_speed if lead_obs_s is not None else 0.0
                    self._overtake_lost_count = 0
            elif d_target <= -2.0:
                lc_direction = 'left'
                if not self._overtaking:
                    self._overtaking = True
                    self._overtake_direction = 'left'
                    self._overtake_start_s = ego_s
                    self._overtake_target_s = lead_obs_s if lead_obs_s is not None else ego_s + 10.0
                    self._overtake_target_speed = lead_obs_speed if lead_obs_s is not None else 0.0
                    self._overtake_lost_count = 0
        self._last_plan_direction = lc_direction

        # Convert Frenet trajectory to Cartesian xy points
        traj_xy = []
        for pt in traj:
            xy = self._frenet_to_cartesian(pt['s'], pt['d'], global_waypoints)
            if xy:
                traj_xy.append(xy)

        target_speed = self.max_speed
        
        # Annotate bypassed obstacles and find the lead vehicle in chosen trajectory
        lead_obs = None
        for i, obs_f in enumerate(obs_frenet):
            obstacles[i]['frenet_s'] = obs_f['s']
            obstacles[i]['frenet_d'] = obs_f['d']
            
            # 【修复】：由于 main.py 废弃了局部轨迹拼接（始终沿全局车道中心线行驶），
            # 真实行驶轨迹的横向偏移量就是 ego_d，不能用未被实际执行的 traj 中的 d_target 来计算安全距离，
            # 否则会导致系统“以为”绕开了大车（不再刹车），但实际却沿直线撞上去。
            min_lat_dist = abs(obs_f['d'] - ego_d)
            
            # If the chosen trajectory has a safe lateral distance, mark as bypassed
            # 动态计算安全距离：(自车宽 1.9 + 障碍物宽) / 2 + 0.2m 安全裕量
            obs_width = obs_f.get('width', 2.0)
            safe_lat_dist = (1.9 + obs_width) / 2.0 + 0.2
            if min_lat_dist >= safe_lat_dist:
                obstacles[i]['bypassed'] = True
            # [NEW] Also mark as bypassed if planner has committed to a lane change away from this obstacle
            # CRITICAL: Only for MOVING obstacles. Stationary hazards must never be bypassed.
            elif abs(self._best_d_target) > 2.0 and obs_f['s'] - ego_s > 2.0 and obs_f.get('speed', 0.0) > 2.0:
                # Ego is actively changing lanes away from this obstacle
                if abs(obs_f['d']) < 1.5:  # Obstacle is in original lane (d≈0)
                    obstacles[i]['bypassed'] = True
                else:
                    obstacles[i]['bypassed'] = False
                    if obs_f['s'] > ego_s:
                        if lead_obs is None or (obs_f['s'] - ego_s) < (lead_obs['s'] - ego_s):
                            lead_obs = obs_f
            else:
                obstacles[i]['bypassed'] = False
                if obs_f['s'] > ego_s:
                    if lead_obs is None or (obs_f['s'] - ego_s) < (lead_obs['s'] - ego_s):
                        lead_obs = obs_f

        # Generate target speed using IDM
        if lead_obs:
            s_dist = lead_obs['s'] - ego_s
            delta_v = ego_state['speed'] - lead_obs['speed']
            a_idm = self._calculate_idm_accel(ego_state['speed'], delta_v, s_dist)
            target_speed = max(0.0, ego_state['speed'] + a_idm * 1.0) # Lookahead 1.0s
            target_speed = min(target_speed, self.max_speed)

            # [NEW] Overtake approach mode: when planner commits to lateral bypass,
            # don't let IDM aggressively brake for the obstacle being bypassed.
            # CRITICAL: Only apply when obstacle is MOVING (not stationary!) and
            # ego has actually started lateral movement (not just planned it).
            abs_d_target = abs(self._best_d_target)
            obs_speed = lead_obs.get('speed', 0.0)
            abs_ego_d = abs(ego_d)

            if abs_d_target > 1.5 and s_dist > 3.0 and abs_ego_d > 0.5:
                # Lane change planned + ego started lateral move:
                # maintain speed to execute quickly. Cap braking at obstacle speed + margin.
                # Works for both moving AND stationary obstacles during committed lane change.
                min_pass_speed = max(obs_speed * 1.1, ego_state['speed'] * 0.85)
                if obs_speed <= 2.0:
                    # Stationary obstacle: still cap braking but at lower threshold
                    min_pass_speed = max(ego_state['speed'] * 0.7, 3.0)
                target_speed = max(target_speed, min(min_pass_speed, self.max_speed))
            elif abs_d_target > 0.4 and s_dist > 5.0 and abs_ego_d > 0.3:
                # Nudge planned + slight lateral offset:
                # moderate the braking but don't eliminate it
                if obs_speed > 2.0:
                    # Moving obstacle: match obstacle speed or 70% ego speed
                    min_nudge_speed = max(obs_speed, ego_state['speed'] * 0.7)
                else:
                    # 【修复】静态障碍绕行速度下限：保持足够动力打方向绕过障碍
                    min_nudge_speed = max(ego_state['speed'] * 0.5, 3.5)
                target_speed = max(target_speed, min(min_nudge_speed, self.max_speed))
            elif abs_d_target > 0.3 and s_dist > 4.0:
                # 【新增】破解绕障刹车死锁（蠕行模式）：
                # 规划器已确认旁边有安全空间 (d_target > 0.3)，但车身还未横向移动过去。
                # 此时必须保持最低的蠕行速度 (如 2.0 m/s)，让车辆有纵向动力去打方向盘。
                # 如果距离逼近到 4 米仍然没能拉开横向距离，则交回 IDM 原生逻辑严格刹停。
                creep_speed = 2.0
                if target_speed < creep_speed:
                    target_speed = creep_speed
            # For stationary obstacles (obs_speed <= 2.0) or ego still centered (abs_ego_d small) that are very close:
            # IDM braking is preserved — ego must brake for stationary hazards.
        else:
            a_idm = self._calculate_idm_accel(ego_state['speed'], 0.0, 999.0)
            target_speed = min(self.max_speed, max(0.0, ego_state['speed'] + a_idm * 1.0))

        # If the planner keeps failing to change lanes, temporarily back off and retry later.
        if lc_direction is None and is_blocked:
            # Only penalize directions that were actually attempted and rejected
            attempted_dirs = []
            for direction, target_d in (('left', -4.0), ('right', 4.0)):
                if now < self._lane_change_retry_until[direction]:
                    continue
                if self._lane_change_possible(ego_state, global_waypoints, direction):
                    attempted_dirs.append(direction)
                    self._lane_change_fail_counts[direction] += 1
                    if self._lane_change_fail_counts[direction] >= 6:
                        self._lane_change_retry_until[direction] = now + 1.0
                        self._lane_change_fail_counts[direction] = 0
        else:
            for direction in ('left', 'right'):
                if direction == lc_direction:
                    self._lane_change_fail_counts[direction] = 0
                else:
                    self._lane_change_fail_counts[direction] = max(0, self._lane_change_fail_counts[direction] - 1)

        return traj_xy, target_speed, lc_direction

    def execute_lane_change(self, ego_location, target_speed_kmh, direction='right', goal_location=None):
        """
        Execute a lane change by planning a reference route on the target lane.

        1. Get current waypoint
        2. Project forward by target speed to plan smooth transition
        3. Move to target lane via get_right_lane() or get_left_lane()
        4. Use GlobalRoutePlanner to trace route to goal, or propagate 300m forward.

        Args:
            ego_location: carla.Location of the ego vehicle
            target_speed_kmh: current target speed in km/h
            direction: 'right' or 'left'
            goal_location: carla.Location of the final destination
        Returns:
            list of carla.Waypoint — new route waypoints, or [] if not feasible
        """
        if self.world is None:
            return []

        carla_map = self.world.get_map()
        current_w = carla_map.get_waypoint(ego_location)
        if current_w is None:
            return []

        # Project forward to do the lane change smoothly
        d_lanechange = max(5.0, target_speed_kmh / 3.6)
        next_wps = current_w.next(d_lanechange)
        if not next_wps:
            return []
        next_w = next_wps[0]

        # Check lane-change legality (bypassed for NOA overtaking to avoid restrictive map tags)
        if direction == 'right':
            target_lane_wp = next_w.get_right_lane()
        else:
            target_lane_wp = next_w.get_left_lane()

        # [修复] 防止变入对向逆行车道：要求目标车道与当前车道方向一致 (lane_id 同号)
        if target_lane_wp is None or target_lane_wp.lane_type != carla.LaneType.Driving or (target_lane_wp.lane_id * next_w.lane_id < 0):
            self._lane_change_fail_counts[direction] += 1
            if self._lane_change_fail_counts[direction] >= 8:
                self._lane_change_retry_until[direction] = __import__('time').time() + 2.0
                self._lane_change_fail_counts[direction] = 0
            return []

        if self.world is not None:
            if self._grp is None:
                self._grp = CARLARoutePlanner(carla_map, 2.0)
            
            destination = None
            if goal_location is not None:
                destination = goal_location
            else:
                # Find a destination 200m ahead on the target lane
                dest_wp = target_lane_wp
                for _ in range(10): # 10 * 20m = 200m
                    nxt = dest_wp.next(20.0)
                    if not nxt:
                        break
                    dest_wp = nxt[0]
                destination = dest_wp.transform.location
                
            try:
                # IMPORTANT: trace from target_lane_wp to destination.
                # The lateral controller will smoothly pull the ego vehicle towards this new path.
                route = self._grp.trace_route(target_lane_wp.transform.location, destination)
                if route:
                    return [wp for wp, _ in route]
            except Exception as e:
                print(f"GlobalRoutePlanner failed during lane change: {e}")

        # Fallback: Propagate forward 200 meters (100 waypoints at 2.0m spacing) on target lane
        path = [target_lane_wp]
        for _ in range(100):
            nxt = path[-1].next(2.0)
            if not nxt:
                break
            path.append(nxt[0])

        return path

    # ------------------------------------------------------------------
    # Lane‑change feasibility — CARLA native API (rabbit8/9 pattern)
    # ------------------------------------------------------------------
    def _lane_change_possible(self, ego_state, waypoints, direction):
        """Check if a lane change is feasible, legal, and safe."""
        if not waypoints:
            return False

        # Primary method: use CARLA native API if world is available
        if self.world is not None:
            try:
                carla_map = self.world.get_map()
                current_w = carla_map.get_waypoint(
                    carla.Location(x=ego_state['x'], y=ego_state['y']))
                if current_w is None:
                    return False

                if direction == 'right':
                    target = current_w.get_right_lane()
                elif direction == 'left':
                    target = current_w.get_left_lane()
                else:
                    return False
                
                # Check if adjacent lane exists and has valid driving type
                if target is None or target.lane_type != carla.LaneType.Driving:
                    return False
                # [修复] 绝对禁止变入对向车道 (在双向单车道中，左边虽然是 Driving 类型，但是是逆行车道)
                if target.lane_id * current_w.lane_id < 0:
                    return False
                return True
            except Exception:
                pass  # Fall through to legacy method

        # Fallback: simple waypoint check (original logic)
        wp = waypoints[min(len(waypoints) // 2, len(waypoints) - 1)]
        if direction == 'left':
            target = wp.get_left_lane()
        else:
            target = wp.get_right_lane()
        if target is None:
            self._lane_change_fail_counts[direction] += 1
            if self._lane_change_fail_counts[direction] >= 8:
                self._lane_change_retry_until[direction] = __import__('time').time() + 2.0
                self._lane_change_fail_counts[direction] = 0
            return False
        
        # [修复] 绝对禁止变入对向车道
        if target.lane_id * wp.lane_id < 0:
            return False

        if hasattr(target, 'lane_type'):
            return target.lane_type == carla.LaneType.Driving
        return True

    def _calculate_idm_accel(self, v, delta_v, s):
        """
        Calculate IDM (Intelligent Driver Model) acceleration.
        v: ego speed (m/s)
        delta_v: ego speed - lead vehicle speed (m/s)
        s: current bumper-to-bumper distance (m)
        """
        s0 = 2.0         # minimum gap (m)
        T = 1.0          # safe time headway (s)
        a_max = self.max_accel
        b_comf = self.b_comf
        v0 = self.max_speed
        
        s_star = s0 + v * T + (v * delta_v) / (2 * math.sqrt(a_max * b_comf))
        
        a_free = a_max * (1 - (v / v0)**4) if v0 > 0 else 0
        a_int = -a_max * (s_star / max(s, 0.1))**2
        return a_free + a_int

    def _mobil_lane_change_clear(self, obs_frenet, ego_s, ego_speed, target_d):
        """Check if lane change is safe and beneficial using MOBIL model."""
        p = 0.3          # politeness factor
        b_safe = self.b_safe     # safe deceleration threshold (m/s^2)
        # 超车变道收益门限：使用 config 值
        a_th = self.a_th  # acceleration threshold for lane change (m/s^2)
        
        new_rear, new_front = None, None
        old_rear, old_front = None, None

        # Strict lateral threshold: 1.5m (half lane width is ~1.75m)
        lat_threshold = self.lat_threshold
        
        # Check for vehicles in the target lane that are directly beside ego (dangerous blind spot)
        for obs in obs_frenet:
            # 修复 1：加宽横向目标车道感知范围，防止旁车稍微偏离中心就被完全无视
            # 只要车辆处于相邻车道区域内（距离中心线 0.8m 到 5.5m），均视为目标车道障碍物
            is_target_side = (obs['d'] > 0.8 and obs['d'] < 5.5) if target_d > 0 else (obs['d'] < -0.8 and obs['d'] > -5.5)
            if not is_target_side:
                continue  # 不在相邻车道，跳过
            
            lon_offset = obs['s'] - ego_s
            # 修复 2：基于相对速度的动态盲区拉伸。极度危险！
            # 必须保证车头和车尾完全安全错开！
            obs_speed = obs.get('speed', 0.0)
            rel_speed = ego_speed - obs_speed
            
            # 如果旁车比我们快(rel_speed < 0)，后方盲区更大；如果自车比旁车快(rel_speed > 0)，前方盲区更大
            back_blind = -5.0 + min(0.0, rel_speed * 1.5)
            front_blind = 6.5 + max(0.0, rel_speed * 1.5)

            # 行为预测：根据旁车预测意图动态调整盲区
            intent = obs.get('predicted_intent', 'unknown')
            if intent == 'decelerate':
                back_blind *= 0.6   # 它在减速，不会追上来
            elif intent == 'accelerate':
                back_blind *= 1.5   # 它在加速，可能追上
            elif intent in ('lc_left', 'lc_right'):
                back_blind *= 1.8   # 它也在变道，可能冲突
                front_blind *= 1.3
            
            if back_blind < lon_offset < front_blind:
                return False
        
        for obs in obs_frenet:
            is_target_lane = (obs['d'] > 0.8 and obs['d'] < 5.5) if target_d > 0 else (obs['d'] < -0.8 and obs['d'] > -5.5)
            is_ego_lane = abs(obs['d']) < lat_threshold
            
            lon_offset = obs['s'] - ego_s
            
            if is_target_lane:
                if lon_offset > 0:
                    if new_front is None or lon_offset < new_front['s'] - ego_s:
                        new_front = obs
                else:
                    if new_rear is None or lon_offset > new_rear['s'] - ego_s:
                        new_rear = obs
            elif is_ego_lane:
                if lon_offset > 0:
                    if old_front is None or lon_offset < old_front['s'] - ego_s:
                        old_front = obs
                else:
                    if old_rear is None or lon_offset > old_rear['s'] - ego_s:
                        old_rear = obs

        # Helper to calculate bumper-to-bumper distance (assuming ~5.0m vehicle length)
        def get_gap(s_front, s_rear):
            return max(0.1, s_front - s_rear - 5.0)

        # Current accelerations
        a_ego_old = self._calculate_idm_accel(ego_speed, ego_speed - old_front['speed'] if old_front else 0, get_gap(old_front['s'], ego_s) if old_front else 999)
        a_old_rear_old = self._calculate_idm_accel(old_rear['speed'] if old_rear else 0, old_rear['speed'] - ego_speed if old_rear else 0, get_gap(ego_s, old_rear['s']) if old_rear else 999)
        a_new_rear_old = self._calculate_idm_accel(new_rear['speed'] if new_rear else 0, new_rear['speed'] - new_front['speed'] if new_rear and new_front else 0, get_gap(new_front['s'], new_rear['s']) if new_rear and new_front else 999)
        
        # Proposed accelerations (after lane change)
        a_ego_new = self._calculate_idm_accel(ego_speed, ego_speed - new_front['speed'] if new_front else 0, get_gap(new_front['s'], ego_s) if new_front else 999)
        a_old_rear_new = self._calculate_idm_accel(old_rear['speed'] if old_rear else 0, old_rear['speed'] - old_front['speed'] if old_rear and old_front else 0, get_gap(old_front['s'], old_rear['s']) if old_rear and old_front else 999)
        a_new_rear_new = self._calculate_idm_accel(new_rear['speed'] if new_rear else 0, new_rear['speed'] - ego_speed if new_rear else 0, get_gap(ego_s, new_rear['s']) if new_rear else 999)
        
        # Safety Criterion (first iron gate)
        if a_new_rear_new < -b_safe:
            return False
            
        # Incentive Criterion (second iron gate)
        ego_advantage = a_ego_new - a_ego_old
        new_rear_disadvantage = a_new_rear_new - a_new_rear_old
        old_rear_advantage = a_old_rear_new - a_old_rear_old
        
        if ego_advantage + p * (new_rear_disadvantage + old_rear_advantage) > a_th:
            return True
            
        return False

    # ------------------------------------------------------------------
    # Trajectory generation helpers
    # ------------------------------------------------------------------
    def _generate_frenet_trajectory(self, s0, d0, v0, d_target, v_target, horizon=None):
        """Generate a smooth trajectory in Frenet coordinates using quintic polynomials."""
        if horizon is None:
            horizon = self.time_horizon
        steps = int(horizon / self.dt)
        traj = []
        for i in range(steps + 1):
            t = i * self.dt
            alpha = t / horizon
            s = s0 + v0 * t + 0.5 * ((v_target - v0) / horizon) * t**2
            d = d0 + (d_target - d0) * (10 * alpha**3 - 15 * alpha**4 + 6 * alpha**5)
            traj.append({'s': s, 'd': d, 't': t})
        return traj

    def _evaluate_trajectory(self, traj, obs_frenet, global_waypoints, d_target, ego_d, is_blocked=False):
        """Cost function: obstacle distance + lateral deviation + lane-change bias.

        Enhanced collision detection for narrow road scenarios.
        """
        cost = 0.0
        has_collision = False
        safe_dist = self.lane_change.get('safe_distance_m', 15.0)
        
        # Detect narrow road scenario: obstacles on both sides
        is_narrow_road = False
        left_obs_count = 0
        right_obs_count = 0
        for obs in obs_frenet:
            if obs['d'] < -1.5:  # Left side obstacle
                left_obs_count += 1
            elif obs['d'] > 1.5:  # Right side obstacle
                right_obs_count += 1
        if left_obs_count > 0 and right_obs_count > 0:
            is_narrow_road = True

        for pt in traj:
            # Check obstacles using Frenet coordinates to avoid adjacent lane false positives
            for obs in obs_frenet:
                # Dynamically calculate collision thresholds
                cname = obs.get('class_name', '').lower()
                if 'truck' in cname or 'fire truck' in cname or 'fire_truck' in cname:
                    dyn_length = 10.0
                    dyn_width = 2.5
                elif 'bus' in cname:
                    dyn_length = 12.0
                    dyn_width = 2.8
                else:
                    dyn_length = self.obs_fallback_length
                    dyn_width = self.obs_fallback_width
                
                obs_width = obs.get('width', dyn_width)
                obs_length = obs.get('length', dyn_length)
                
                # Reduce safety margin for narrow road scenarios to allow creeping through
                safety_multiplier = 0.5 if is_narrow_road else 1.0
                lat_collision_threshold = (self.ego_width + obs_width) / 2.0 + self.safe_lat_clearance * safety_multiplier
                lon_collision_threshold = (self.ego_length + obs_length) / 2.0 + self.safe_lon_clearance * safety_multiplier

                lat_dist = abs(pt['d'] - obs['d'])
                
                # If obstacle is laterally too far from the trajectory point, it's not a threat
                if lat_dist > lat_collision_threshold + 1.0:
                    continue  
                
                t = pt.get('t', 0.0)
                # 行为预测：根据预测意图调整障碍物纵向外推速度
                obs_speed = obs.get('speed', 0.0)
                intent = obs.get('predicted_intent', 'unknown')
                if intent == 'decelerate':
                    obs_speed *= 0.5   # 减速中的车，未来位置增长更慢
                elif intent == 'accelerate':
                    obs_speed *= 1.3   # 加速中的车，未来位置增长更快
                obs_s_at_t = obs['s'] + obs_speed * t
                lon_dist = abs(pt['s'] - obs_s_at_t)
                
                # Bounding box collision check
                if lat_dist <= lat_collision_threshold and lon_dist <= lon_collision_threshold:
                    cost += 1000.0
                    has_collision = True
                elif lon_dist < safe_dist:
                    # Scale proximity penalty based on lateral distance.
                    # Full penalty if directly ahead (lat_dist ~ 0).
                    # Reduced penalty if it's safely to the side.
                    lat_penalty_factor = max(0.0, 1.0 - (lat_dist / (lat_collision_threshold + 0.5)))
                    # Increase penalty in narrow road scenarios — but only slightly,
                    # the priority is to ALLOW passing, not discourage it.
                    penalty_multiplier = 0.7 if is_narrow_road else 1.0
                    cost += (safe_dist - lon_dist) * 30.0 * lat_penalty_factor * penalty_multiplier
            
            # Lateral deviation cost: penalize deviation from the target centerline
            # This ensures smooth convergence to target d
            cost += abs(pt['d'] - d_target) * 5.0
            
            # (Removed center-line keeping cost in narrow roads to allow lateral adjustment for creeping)

        if has_collision:
            cost += 1e9
            if abs(d_target) >= 0.1:
                cost += 1e9  # Make sure staying in lane is strongly preferred if all paths collide

        # Only apply the massive blocked penalty if the trajectory itself doesn't cause a collision
        if is_blocked and abs(d_target) < 0.1 and not has_collision:
            cost += 200000.0  # Massive penalty for staying in a blocked lane
        # Between-lanes penalty: strongly discourage trajectories that linger between lanes
        # This forces the planner to commit to either staying in lane (d≈0) or full lane change (d≈±3.5)
        if is_blocked and 1.5 < abs(d_target) < 3.0 and not has_collision:
            cost += 30000.0

        # Central bias: Force the car to return to center line (d=0) when safe
        abs_target = abs(d_target)
        if abs_target > 0.1:
            if abs_target <= 2.6:
                # Nudge penalty - stronger during blocked state to push planner toward lane change
                nudge_mult = 3.0 if getattr(self, '_is_blocked_now', False) else 1.0
                cost += 8.0 * abs_target * nudge_mult
            else:
                # Lane change penalty
                # [NEW] 超车期间沉没成本归零，确保果断完成变道动作
                lc_cost = 0.0 if getattr(self, '_overtaking', False) else 60.0
                cost += lc_cost

        # 【修复】轨迹一致性惩罚 (Consistency Cost)
        # 惩罚与上一帧不同的 d_target 选择，抑制帧间振荡（"画龙"）
        # 原来的代码从未设置 _last_plan_d 导致此惩罚从未生效！
        d_change_from_last = abs(d_target - self._last_plan_d)
        if d_change_from_last > 0.05:
            # 偏移变化越大 → 惩罚越重，防止来回摇摆
            consistency_penalty = d_change_from_last * 25.0
            if getattr(self, '_overtaking', False):
                consistency_penalty *= 0.3  # 超车期间放宽一致性约束
            cost += consistency_penalty

        # [NEW] 借道轨迹动态熔断 (对向来车强惩罚)
        if d_target < -1.5 and getattr(self, '_oncoming_vehicle_present', False):
            cost += 80000.0  # 若对向有来车，严禁向左借道

        # Small penalty for lateral movement to prevent jitter
        cost += abs(d_target - ego_d) * 2.0

        return cost

    def _cartesian_to_frenet(self, x, y, waypoints):
        """Convert Cartesian coordinates to Frenet (s, d) using nearest reference point.
        
        In CARLA:
        - d > 0 means RIGHT of the path (from driver perspective)
        - d < 0 means LEFT of the path
        """
        if not waypoints or len(waypoints) < 2:
            return 0.0, 0.0
        best_s, best_d = 0.0, 0.0
        best_dist = float('inf')
        for i, wp in enumerate(waypoints):
            loc = wp.transform.location if hasattr(wp, 'transform') else wp
            wx, wy = loc.x, loc.y
            dist = np.sqrt((x - wx)**2 + (y - wy)**2)
            if dist < best_dist:
                best_dist = dist
                best_s = i * 2.0  # approximate arc length
                yaw = np.radians(loc.rotation.yaw if hasattr(loc, 'rotation') else 0)
                dx, dy = x - wx, y - wy
                # CORRECTED: d > 0 means RIGHT of the path
                # Using the same convention as _frenet_to_cartesian
                right_dir_x = np.sin(yaw)
                right_dir_y = -np.cos(yaw)
                # d is the projection onto the right direction vector
                best_d = dx * right_dir_x + dy * right_dir_y
        return best_s, best_d

    def _frenet_to_cartesian(self, s, d, waypoints):
        """Convert Frenet (s, d) back to Cartesian (x, y) with linear interpolation.
        
        In CARLA:
        - d > 0 means RIGHT of the path (from driver perspective)
        - d < 0 means LEFT of the path
        - The lateral offset is perpendicular to the path direction (yaw)
        """
        if not waypoints:
            return None
        
        # Ensure s is non-negative
        s = max(0.0, s)
        s_idx = s / 2.0
        idx1 = int(s_idx)
        idx2 = idx1 + 1
        
        idx1 = max(0, min(idx1, len(waypoints) - 1))
        idx2 = max(0, min(idx2, len(waypoints) - 1))
        
        wp1 = waypoints[idx1]
        wp2 = waypoints[idx2]
        
        loc1 = wp1.transform.location if hasattr(wp1, 'transform') else wp1
        loc2 = wp2.transform.location if hasattr(wp2, 'transform') else wp2
        
        yaw1 = np.radians(loc1.rotation.yaw if hasattr(loc1, 'rotation') else 0)
        yaw2 = np.radians(loc2.rotation.yaw if hasattr(loc2, 'rotation') else 0)
        
        if idx1 == idx2:
            base_x, base_y, base_yaw = loc1.x, loc1.y, yaw1
        else:
            ratio = s_idx - int(s_idx)
            base_x = loc1.x + ratio * (loc2.x - loc1.x)
            base_y = loc1.y + ratio * (loc2.y - loc1.y)
            dyaw = (yaw2 - yaw1 + np.pi) % (2 * np.pi) - np.pi
            base_yaw = yaw1 + ratio * dyaw
        
        # CORRECTED: d > 0 means RIGHT of path
        # The lateral direction is 90 degrees clockwise from path direction (yaw)
        # So the unit vector for d is (cos(yaw + pi/2), sin(yaw + pi/2)) = (-sin(yaw), cos(yaw))
        # But when converting back, we want d > 0 to be on the RIGHT side
        # In CARLA coordinates (X=East, Y=North), yaw=0 means facing North
        # Right of North is East (positive X), so for yaw=0, d > 0 should add to X
        # cos(0 + pi/2) = 0, sin(0 + pi/2) = 1, which gives (0, 1) pointing North - WRONG!
        # We need (1, 0) for East when yaw=0, which is cos(yaw - pi/2), sin(yaw - pi/2)
        # cos(-pi/2) = 0, sin(-pi/2) = -1 - still wrong
        # 
        # Correct approach: For yaw=0 (North), right is East (+X), so lateral vector = (1, 0)
        # The lateral direction is yaw + 90 degrees in the world coordinate system
        # In standard math coordinates: right = (cos(yaw + pi/2), sin(yaw + pi/2))
        # In CARLA (Y-up essentially): right = (cos(yaw - pi/2), sin(yaw - pi/2))
        # 
        # Actually, let's think simpler: if we're facing North (yaw=0), moving right goes East (+X)
        # If we're facing East (yaw=90), moving right goes South (-Y)
        # So: right_direction_x = cos(yaw - 90) = sin(yaw)
        #     right_direction_y = sin(yaw - 90) = -cos(yaw)
        
        # CORRECT FORMULA: d > 0 means RIGHT (from driver's perspective)
        right_dir_x = np.sin(base_yaw)
        right_dir_y = -np.cos(base_yaw)
        
        x = base_x + d * right_dir_x
        y = base_y + d * right_dir_y
        return [x, y]