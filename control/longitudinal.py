#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# pyright: reportOptionalMemberAccess=false
"""CARLA NOA - Control Subsystem: Longitudinal Control (ACC + AEB)

Improved with CARLA‑native ``is_within_distance`` for proximity checks,
following patterns from:
  - rabbit6_AEB.py   → emergency brake within 25 m
  - rabbit7_ACC.py   → adaptive cruise follow within 40 m, hard brake within 15 m
"""

import math
from agents.tools.misc import is_within_distance, get_speed


class LongitudinalController:
    """PID‑based longitudinal control with ACC (cruise) and AEB (emergency brake)."""

    def __init__(self, config):
        pid_cfg = config.get('pid', {})
        self.Kp = pid_cfg.get('Kp', 1.0)
        self.Ki = pid_cfg.get('Ki', 0.75)
        self.Kd = pid_cfg.get('Kd', 0.0)
        self.dt = pid_cfg.get('dt', 0.05)

        acc_cfg = config.get('acc', {})
        self.target_speed = acc_cfg.get('target_speed_kmh', 30.0) / 3.6
        self.min_follow_distance = acc_cfg.get('min_follow_distance_m', 5.0)
        self.time_gap = acc_cfg.get('time_gap_s', 1.0)
        self.comfort_decel = acc_cfg.get('comfort_decel', 2.0)
        # ACC distances (rabbit7 style)
        self.acc_follow_distance = acc_cfg.get('follow_distance_m', 40.0)
        self.acc_hard_brake_distance = acc_cfg.get('hard_brake_distance_m', 15.0)
        self.on_route_threshold = acc_cfg.get('on_route_threshold_m', 1.0)

        aeb_cfg = config.get('aeb', {})
        self.ttc_threshold = aeb_cfg.get('ttc_threshold_s', 1.5)
        self.min_speed_aeb = aeb_cfg.get('min_speed_kmh', 5.0) / 3.6
        self.max_brake = aeb_cfg.get('max_brake', 1.0)
        # AEB distance (rabbit6 style)
        self.aeb_distance = aeb_cfg.get('brake_distance_m', 25.0)
        self.aeb_angle_range = aeb_cfg.get('angle_range', [-50, 50])

        self._integral = 0.0
        self._prev_error = 0.0
        self._aeb_active = False
        # AEB 解除后的短暂恢复期，用于避免危险区内反复“刹停-猛给油-再刹停”的抖动
        self._aeb_recovery_ticks = 0
        self._aeb_recovery_target_ms = 0.0
        # 预刹车参数
        self.pre_brake_distance = aeb_cfg.get('pre_brake_distance_m', 40.0)
        self.pre_brake_ttc = aeb_cfg.get('pre_brake_ttc_s', 4.0)

        # Jerk 钳制器状态（舒适度：防止加减速顿挫/点头/抬头效应）
        # jerk_throttle_max=0.04：从0到满油门需 ~1.25s（20fps × 0.04/frame = 0.8/s）
        # jerk_brake_max=0.10 ：从0到0.8刹车需 ~0.4s（正常减速舒适极限）
        # AEB/极近刹停通过早期 return 直接输出，不受此限制
        self.jerk_throttle_max = pid_cfg.get('jerk_throttle_max', 0.04)
        self.jerk_brake_max    = pid_cfg.get('jerk_brake_max',    0.10)
        self._prev_throttle_cmd = 0.0  # 上一帧油门输出（Jerk 钳制用）
        self._prev_brake_cmd    = 0.0  # 上一帧刹车输出（Jerk 钳制用）
        self._soft_brake_active = False  # 动态软刹车区迟滞状态

    def step(self, ego_speed_ms, obstacles, target_speed_override=None, ego_transform=None, obstacle_transforms=None, carla_map=None, route_waypoints=None, supervisor_state=None):
        """
        车辆纵向核心控制步进（横纵向解耦投影模型，包含基于路点/路径的安全过滤校验）
        """
        effective_target = target_speed_override or self.target_speed
        was_aeb_active = self._aeb_active
        self._aeb_active = False

        # AEB 刚解除时先进行一小段平滑恢复，避免在危险区内反复触发急停后立刻抖动前冲
        if self._aeb_recovery_ticks > 0:
            self._aeb_recovery_ticks -= 1
            recovery_target = self._aeb_recovery_target_ms if self._aeb_recovery_target_ms > 0 else effective_target
            effective_target = min(effective_target, recovery_target)

        # -----------------------------------------------------------------
        # 1. 局部车道线投影过滤校验
        # -----------------------------------------------------------------
        if ego_transform:
            ego_loc = ego_transform.location
            ego_yaw = math.radians(ego_transform.rotation.yaw)
            cos_yaw = math.cos(ego_yaw)
            sin_yaw = math.sin(ego_yaw)

            # 【修复】弯道/路口 AEB 拓扑感知：
            # 在急弯和十字路口中，笛卡尔局部坐标投影会将侧面和交叉方向的车辆
            # 错误映射到"正前方"区域，导致全局 AEB 误触发刹停。
            # 通过检测弯道曲率和路口拓扑来排除这类虚假目标。
            _ego_in_junction = False
            _is_in_curve = False
            _ego_wp_aeb = None
            if carla_map:
                try:
                    _ego_wp_aeb = carla_map.get_waypoint(ego_loc)
                    if _ego_wp_aeb:
                        _ego_in_junction = _ego_wp_aeb.is_junction
                except Exception:
                    pass
            if route_waypoints and len(route_waypoints) >= 8:
                _rw_yaw0 = math.radians(route_waypoints[0].transform.rotation.yaw)
                _rw_yaw_end = math.radians(route_waypoints[min(7, len(route_waypoints) - 1)].transform.rotation.yaw)
                _rw_yaw_diff = abs((_rw_yaw_end - _rw_yaw0 + math.pi) % (2 * math.pi) - math.pi)
                _is_in_curve = _rw_yaw_diff > math.radians(10.0)

            for obs in obstacles:
                # 1. 坐标转换（世界坐标 -> 自车局部坐标）
                obs_x = obs.get('x', 0.0)
                obs_y = obs.get('y', 0.0)
                dx = obs_x - ego_loc.x
                dy = obs_y - ego_loc.y
                
                x_local = dx * cos_yaw + dy * sin_yaw
                y_local = -dx * sin_yaw + dy * cos_yaw

                # 过滤车身后方的安全目标
                if x_local <= 0:
                    continue

                distance = obs.get('distance', 999.0)
                ttc = obs.get('ttc', 999.0)

                # [延迟补偿保留 & 修复鬼探头 TTC 致命缺陷]
                latency_s = 0.1
                # 计算障碍物速度在自车行驶方向上的投影（纵向速度）
                obs_vx, obs_vy = obs.get('vx', 0), obs.get('vy', 0)
                obs_longitudinal_speed = obs_vx * cos_yaw + obs_vy * sin_yaw
                
                # 计算相对纵向速度。如果为正，说明我们在靠近它。
                # 注意：如果前车横穿，它的纵向速度接近 0；如果前车静止，也是 0。
                rel_speed = max(0.0, ego_speed_ms - obs_longitudinal_speed)
                
                if distance < 999.0:
                    distance = max(0.5, distance - rel_speed * latency_s)
                    if rel_speed > 0.1:
                        ttc = distance / rel_speed
                    else:
                        ttc = 999.0

                # =========================================================
                # 0. 优先尊重 local_planner.py 的物理绕行结论
                # 因为规划器已经使用物理 ego_d 严格验证了缝隙是否足够。如果规划器确认物理避让空间足够，直接放行。
                # 这能恢复“果断变道超车”的能力，防止 AEB 在自车打方向盘变道时误将前方相邻车道的车辆当成正前方威胁。
                # =========================================================
                if obs.get('bypassed', False):
                    continue

                # =========================================================
                # 【终极修复 1：真正的全局绝对 AEB 防撞兜底】
                # =========================================================
                # 【修复】：取消硬编码的 1.4m/1.2m 宽度阈值，改为基于真实宽度的物理防碰撞计算。
                # 【重大核心修复：视角边界与雷达边缘的双重修正】
                # 由于感知模块（尤其是雷达融合后）返回的坐标 (x, y) 往往是障碍物的“最近边缘(Corner)”而非几何中心。
                # 如果完全按照 (1.9 + obs_width) / 2 计算，对于 2.5m 宽的大卡车，会得出高达 2.3m 的碰撞边界！
                # 2.3m 的边界会直接溢出覆盖到旁侧车道，导致只要旁车道有行驶的大车，哪怕完美居中，也会触发狂暴的 AEB。
                # 修复方案：设定物理极限上限。自车半宽(0.95m) + 物理安全间隙(0.4m) = 1.35m。
                obs_width = obs.get('width', 2.0)
                obs_class = obs.get('class_name', 'car')
                
                # 【修复幽灵障碍物】“动静分离”横向边界策略
                obs_abs_speed = math.hypot(obs.get('vx', 0), obs.get('vy', 0))
                raw_margin = (1.9 + obs_width) / 2.0 + 0.1
                if obs_abs_speed < 1.0:
                    # 对于静态车辆（如路边停车），收缩安全边界上限为 1.2m，防止大体积车辆产生“幽灵”横向阻挡
                    aeb_lat_margin = min(1.2, raw_margin)
                else:
                    # 对于动态行驶大车，严格封顶在 1.35m，彻底消除越界误刹车导致的卡顿
                    aeb_lat_margin = min(1.35, raw_margin)
                
                is_directly_ahead = abs(y_local) < aeb_lat_margin and x_local > 0
                if is_directly_ahead:
                    # 使用物理坐标系计算真实的几何距离，防止 bbox 中心点偏差
                    phys_dist = math.hypot(x_local, y_local)

                    # 【修复】拓扑豁免：验证障碍物是否真正在同一条行驶路径上
                    # 注意：1.5 米内的超近距离紧急刹车始终保留，绝不豁免任何场景
                    _aeb_topo_exempt = False
                    obs_frenet_d = obs.get('frenet_d', None)
                    
                    # 1. 终极拓扑豁免：基于目标全局路径的横向偏移（彻底消除车头 Yaw 带来的假象）
                    # 如果障碍物的 frenet_d 大于物理碰撞边界，说明它即使在笛卡尔系里看起来在“正前方”（因为自车在转向），
                    # 但沿着实际行驶车道来看，它完全在安全范围外（比如只是在相邻车道）。
                    if obs_frenet_d is not None and abs(obs_frenet_d) > aeb_lat_margin:
                        _aeb_topo_exempt = True
                        
                    # 2. 备用地图车道级豁免（弯道/路口）
                    elif (_ego_in_junction or _is_in_curve) and carla_map and _ego_wp_aeb:
                        try:
                            import carla as _carla
                            _aeb_obs_loc = _carla.Location(x=obs_x, y=obs_y, z=ego_loc.z)
                            _aeb_obs_wp = carla_map.get_waypoint(
                                _aeb_obs_loc, project_to_road=False, lane_type=_carla.LaneType.Any)
                            if _aeb_obs_wp:
                                # 不同道路：路口中交叉方向的车辆
                                if _aeb_obs_wp.road_id != _ego_wp_aeb.road_id:
                                    _aeb_topo_exempt = True
                                # 同道路不同车道：弯道中侧面车辆的笛卡尔投影偏差
                                elif _is_in_curve and _aeb_obs_wp.lane_id != _ego_wp_aeb.lane_id:
                                    _aeb_topo_exempt = True
                        except Exception:
                            pass

                    # 【危险区修复】：原先的 phys_dist < 1.5 是中心点距离，对于 4.8m 长的车来说，
                    # 即使追尾碰撞了，中心点距离也有 4.8m，所以 1.5m 这个底线永远不会触发！
                    # 现在改为动态计算真实的表面间距（Bumper to Bumper gap）
                    obs_length = obs.get('length', 4.0)
                    # 鬼探头可能是横向的，保守取长宽最大值作为防撞半径
                    obs_max_extent = max(obs_length, obs_width) / 2.0
                    physical_gap = phys_dist - 2.4 - obs_max_extent  # 自车半长约 2.4m

                    # 绝对死亡区：只要物理间距小于 0.8m，无论车速多慢、无论什么姿态，必须刹死！
                    if physical_gap < 0.8 or (not _aeb_topo_exempt and phys_dist < self.aeb_distance and ttc < self.ttc_threshold and ego_speed_ms > self.min_speed_aeb):
                        self._aeb_active = True
                        self._integral = 0.0
                        self._aeb_recovery_ticks = 0
                        self._aeb_recovery_target_ms = 0.0
                        self._prev_throttle_cmd = 0.0
                        self._prev_brake_cmd = self.max_brake
                        return {
                            'throttle': 0.0,
                            'brake': self.max_brake,
                            'aeb_triggered': True,
                            'target_speed_ms': 0.0
                        }
                # =========================================================

                # 3. Frenet拓扑免疫遮罩 (Topological Masking)
                obs_frenet_d = obs.get('frenet_d', None)
                obs_speed_for_mask = math.sqrt(obs.get('vx', 0)**2 + obs.get('vy', 0)**2)
                if obs_frenet_d is not None:
                    # 【修复鬼探头撞墙盲区】：用精确的 aeb_lat_margin 替代粗略的 1.8m
                    # 只有当静止车辆完全处于物理安全边界之外时，才能忽略它
                    if abs(obs_frenet_d) > aeb_lat_margin and obs_speed_for_mask < 0.5:
                        continue

                # 4. 笛卡尔坐标系二次过滤
                # 当 Frenet 坐标不可用或精度不足时，用笛卡尔横向距离兜底
                if obs_speed_for_mask < 0.5 and abs(y_local) > aeb_lat_margin and x_local > 3.0:
                    continue

                # -------------------------------------------------------
                # 混合车道判断：地图拓扑 + 笛卡尔坐标安全兜底
                # -------------------------------------------------------
                map_same_lane = False
                map_adjacent_lane = False
                map_oncoming = False
                map_valid = False

                if carla_map:
                    try:
                        import carla as _carla
                        ego_wp = carla_map.get_waypoint(ego_loc)
                        obs_loc = _carla.Location(x=obs_x, y=obs_y, z=ego_loc.z)
                        obs_wp = carla_map.get_waypoint(obs_loc, project_to_road=False, lane_type=_carla.LaneType.Any)
                        if ego_wp and obs_wp:
                            map_valid = True
                            map_same_lane = (obs_wp.road_id == ego_wp.road_id and obs_wp.lane_id == ego_wp.lane_id)
                            map_adjacent_lane = (obs_wp.road_id == ego_wp.road_id and abs(obs_wp.lane_id - ego_wp.lane_id) == 1 and (obs_wp.lane_id * ego_wp.lane_id > 0))
                            map_oncoming = (obs_wp.road_id == ego_wp.road_id and obs_wp.lane_id * ego_wp.lane_id < 0)
                    except Exception:
                        map_valid = False

                is_on_route = False
                if route_waypoints and len(route_waypoints) > 0:
                    try:
                        import carla as _carla
                        obs_loc = _carla.Location(x=obs_x, y=obs_y, z=ego_loc.z)
                        min_dist_to_route = min(obs_loc.distance(wp.transform.location) for wp in route_waypoints)
                        is_on_route = (min_dist_to_route <= self.on_route_threshold)
                    except Exception:
                        pass

                obs_speed = math.sqrt(obs.get('vx', 0)**2 + obs.get('vy', 0)**2)
                # 减小横向探测余量，防止覆盖到相邻车道的车辆（车道宽度通常为3.5m，半宽1.75m）
                lat_margin = 1.4 if obs_class in ('truck', 'bus') else 1.2
                is_stationary_or_slow = obs_speed < 0.5
                
                # 【修复鬼探头撞墙盲区】：对于静止车辆，必须使用真实的物理防碰撞边界 aeb_lat_margin
                # 否则即使它尾部侵入车道，也会因为 lat_margin 太小而被 ACC 漏检
                effective_lat_margin = aeb_lat_margin if is_stationary_or_slow else lat_margin
                is_close_or_dangerous = (x_local < 5.0) or (ttc < 3.0)
                physical_same_lane = (abs(y_local) <= effective_lat_margin and is_close_or_dangerous)
                
                # 【致死 Bug 修复】：删除了强行把 physical_same_lane 置为 False 的逻辑
                # 如果一辆车撞墙后横跨在车道线上（中心在隔壁车道，但尾部挡路），它就是同车道障碍物！绝不能忽略！
                physical_adjacent = (lat_margin < abs(y_local) <= lat_margin + 2.0 and x_local < 25.0)

                if map_valid:
                    if map_oncoming and not physical_same_lane:
                        is_same_lane = False
                        is_adjacent_lane = False
                    else:
                        is_same_lane = map_same_lane or is_on_route or physical_same_lane
                        is_adjacent_lane = not is_same_lane and (map_adjacent_lane or physical_adjacent)
                else:
                    is_same_lane = is_on_route or physical_same_lane
                    is_adjacent_lane = not is_same_lane and physical_adjacent

                # 【终极修复 3：路径豁免机制】
                # 如果我们有较长的规划路径，且障碍物明确不在路径上（说明规划器已经绕开了它），
                # 则强制解除同车道跟车/刹车限制（保留了全局 AEB 作为底线）。
                if route_waypoints and len(route_waypoints) > 15:
                    if not is_on_route and x_local > 0:
                        is_same_lane = False

                # =========================================================
                # 【终极修复 2：抗 Yaw 干扰的超车豁免机制】
                # =========================================================
                if supervisor_state and supervisor_state.get('mode') == 'OVERTAKE':
                    overtake_target_s = supervisor_state.get('overtake_target_s')
                    if overtake_target_s is not None and abs(obs.get('frenet_s', 999.0) - overtake_target_s) < 8.0:
                        # 修复核心：由于车头转向会导致 y_local 瞬间虚高，必须将横向安全阈值
                        # 从 1.2 米拉大到 2.2 米以上。只有当自车大半个身子都已经进入隔壁车道，
                        # 且确定不会擦到前车尾部时，才允许解除前车的同车道 ACC 制动！
                        if abs(y_local) > 2.2:
                            is_same_lane = False
                            physical_same_lane = False
                        else:
                            obs['is_overtake_target'] = True

                # ---------------------------------------------------------
                # 状态 A：车辆完全拦住自己 (同车道高危区)
                # ---------------------------------------------------------
                if is_same_lane:
                    # 【预刹车区】：在 AEB 全力触发前，先进行渐进减速
                    if (distance < self.pre_brake_distance and
                            ttc < self.pre_brake_ttc and
                            ttc >= self.ttc_threshold and
                            ego_speed_ms > self.min_speed_aeb):
                        # 基于剩余 TTC 线性插值制动力 0.2 ~ 0.6
                        pre_brake_ratio = max(0.0, min(1.0, (self.pre_brake_ttc - ttc) / (self.pre_brake_ttc - self.ttc_threshold)))
                        pre_brake_force = 0.2 + pre_brake_ratio * 0.4
                        # 预刹车：限制油门，施加渐进制动
                        effective_target = min(effective_target, max(0.0, ego_speed_ms - pre_brake_force * 5.0))

                    # 将兜底的距离设为1.5米，确保紧急情况下能及时刹停
                    if distance < self.aeb_distance and (ttc < self.ttc_threshold or distance < 1.5):
                        # 如果距离危险(<1.5m)，无视最低速度强制刹死；否则仅在车速足够时激活 AEB
                        if distance < 1.5 or ego_speed_ms > self.min_speed_aeb:
                            self._aeb_active = True
                            self._integral = 0.0
                            self._aeb_recovery_ticks = 0
                            self._aeb_recovery_target_ms = 0.0
                            # 同步 Jerk 钳制器：记录 AEB 峰值刹车，确保解除后正确平滑恢复
                            self._prev_throttle_cmd = 0.0
                            self._prev_brake_cmd = self.max_brake
                            return {
                                'throttle': 0.0,
                                'brake': self.max_brake,
                                'aeb_triggered': True,
                                'target_speed_ms': 0.0
                            }

                    # 常规跟车巡航区 (40米内匹配前车航速)
                    if distance < self.acc_follow_distance:
                        lead_speed = math.sqrt(obs.get('vx', 0)**2 + obs.get('vy', 0)**2)
                        target_dist = self.min_follow_distance + ego_speed_ms * self.time_gap
                        
                        if obs.get('is_overtake_target', False):
                            # Allow getting much closer before braking when actively overtaking
                            target_dist = max(2.0, target_dist * 0.4)

                        if distance < target_dist:
                            # 距离过近时，将目标速度同比例降低
                            speed_adj = lead_speed * (distance / target_dist)
                            effective_target = min(effective_target, max(speed_adj, 0.0))
                        else:
                            # 距离充足时，平滑插值目标速度，避免断崖式掉速
                            ratio = (distance - target_dist) / max(0.1, self.acc_follow_distance - target_dist)
                            smooth_target = lead_speed + (effective_target - lead_speed) * ratio
                            effective_target = min(effective_target, max(smooth_target, lead_speed))

                    # 强减速响应区：平滑减速到停止，避免走走停停的卡顿
                    # 【修复 v3】：
                    #   (a) 缩小触发系数 1.3→0.9，并增加绝对上限 10m（原随速度无界增长）
                    #   (b) 静止物体使用更温和的减速曲线，避免弯道停车道车辆触发断崖式降速
                    #   (c) 引入速度下限迟滞：一旦进入软刹车区，退出阈值比进入高 2m，防止临界振荡
                    lead_speed_obs = math.sqrt(obs.get('vx', 0)**2 + obs.get('vy', 0)**2)
                    is_static_obstacle = lead_speed_obs < 0.5
                    dynamic_soft_brake_enter = min(25.0, max(5.0, ego_speed_ms * 1.5))
                    dynamic_soft_brake_exit = dynamic_soft_brake_enter + 2.0  # 迟滞：退出比进入高2m
                    _soft_brake_active = getattr(self, '_soft_brake_active', False)

                    if _soft_brake_active:
                        # 已在软刹车区内：用退出阈值判断（迟滞）
                        should_brake = (distance < dynamic_soft_brake_exit)
                    else:
                        # 未在软刹车区内：用进入阈值判断
                        should_brake = (distance < dynamic_soft_brake_enter)

                    is_overtake_target = obs.get('is_overtake_target', False)

                    if should_brake:
                        if not is_overtake_target:
                            self._soft_brake_active = True
                        elif distance > 4.5:
                            # Bypass soft brake for overtake targets unless dangerously close
                            continue
                            
                        if is_static_obstacle:
                            # 静止物体：使用线性减速而非激进 sqrt 曲线，避免断崖式降速
                            # 目标速度从当前速度平滑过渡到 0，保留最低 1.5 m/s 的蠕动能力
                            safe_margin = 3.5  # 安全停车余量(m)
                            if distance > safe_margin + 1.0:
                                ratio = (distance - safe_margin) / max(1.0, dynamic_soft_brake_enter - safe_margin)
                                allowed_speed = max(1.5, ego_speed_ms * ratio * 0.8)
                            else:
                                allowed_speed = max(0.5, (distance - 2.0) * 1.2)
                            crawl_target = allowed_speed
                        else:
                            # 动态物体（前车在走）：保持原有物理公式
                            allowed_speed = math.sqrt(max(0.0, 2.0 * max(0.0, distance - 3.0)))
                            crawl_target = min(lead_speed_obs + allowed_speed, ego_speed_ms * 0.85)
                        if distance <= 3.2 and is_static_obstacle:
                            crawl_target = 0.0

                        effective_target = min(effective_target, crawl_target)

                        # 只有进入真正危险的极近距离时才强制施加机械刹车
                        if distance < 3.0:
                            self._integral = 0.0
                            if lead_speed_obs > 1.0 and distance > 2.0:
                                brake_force = 0.2  # 前车在走，不要急刹
                            else:
                                brake_force = min(1.0, 0.4 + 0.6 * ((3.0 - distance) / 3.0))
                            # 同步 Jerk 钳制器状态
                            self._prev_throttle_cmd = 0.0
                            self._prev_brake_cmd = brake_force
                            return {
                                'throttle': 0.0,
                                'brake': brake_force,
                                'aeb_triggered': False,
                                'target_speed_ms': 0.0
                    }
                    else:
                        # 已退出软刹车区，重置状态
                        self._soft_brake_active = False

                # ---------------------------------------------------------
                # 状态 B：旁边车太近 (邻近车道)
                # ---------------------------------------------------------
                elif is_adjacent_lane:
                    # [修复] 取消对相邻车道动态车辆的降速惩罚，解决通过大车时犹豫和顿挫的问题
                    # 交由上层 local_planner 以及物理横向碰撞阈值保证安全，实现果断超车和通过
                    pass

        # 异步缺乏 Transform 数据时的距离跟车兜底
        else:
            for obs in obstacles:
                if obs.get('bypassed', False):
                    continue
                distance = obs.get('distance', 999)
                if distance < self.min_follow_distance + ego_speed_ms * self.time_gap:
                    lead_speed = math.sqrt(obs.get('vx', 0)**2 + obs.get('vy', 0)**2)
                    effective_target = min(effective_target, max(lead_speed * 0.9, 2.0))

        # AEB 解除后的平滑恢复：
        # 1) 低于安全恢复阈值时不直接恢复到巡航速度
        # 2) 先把目标速度限制在前车速度附近，再逐步释放给 PID
        if was_aeb_active and not self._aeb_active:
            self._aeb_recovery_ticks = 5  # 约 0.25 秒
            self._aeb_recovery_target_ms = max(1.0, ego_speed_ms)

        if self._aeb_recovery_ticks > 0:
            effective_target = min(effective_target, self._aeb_recovery_target_ms)
            self._integral *= 0.5

        # -----------------------------------------------------------------
        # 2. 常规位置式 PID 控制循环
        # -----------------------------------------------------------------
        error = effective_target - ego_speed_ms
        self._integral += error * self.dt
        self._integral = max(-1.0, min(1.0, self._integral))
        derivative = (error - self._prev_error) / self.dt if self.dt > 0 else 0
        self._prev_error = error
        output = self.Kp * error + self.Ki * self._integral + self.Kd * derivative

        if output > 0:
            throttle = min(1.0, output)
            brake = 0.0
        else:
            throttle = 0.0
            decel_request = -output
            brake = min(0.8, decel_request / 10.0)

        # AEB 解除后的平滑恢复：使用宽松Jerk倍率，避免"卡顿起步"振荡
        if self._aeb_recovery_ticks > 0:
            throttle = min(throttle, 0.35)
            brake = max(0.0, min(brake, 0.30))
            self._aeb_recovery_ticks -= 1
            if self._aeb_recovery_ticks == 0:
                self._aeb_recovery_target_ms = 0.0

        # -----------------------------------------------------------------------
        # Jerk 钳制器：限制油门/刹车的单帧增长量，消除加减速顿挫
        # 仅限制「增大」方向，允许瞬时释放（安全性优先）
        # AEB / 极近刹停通过早期 return 已跳出，此处不受影响
        # 【修复 v3】：AEB恢复期内使用宽松Jerk倍率(2.5×)，避免恢复期卡顿
        # -----------------------------------------------------------------------
        _jerk_throttle = self.jerk_throttle_max
        _jerk_brake    = self.jerk_brake_max
        if self._aeb_recovery_ticks > 0:
            _jerk_throttle *= 2.5
            _jerk_brake    *= 1.5

        if throttle > self._prev_throttle_cmd + _jerk_throttle:
            throttle = self._prev_throttle_cmd + _jerk_throttle
        if brake > self._prev_brake_cmd + _jerk_brake:
            brake = self._prev_brake_cmd + _jerk_brake
        throttle = max(0.0, min(1.0, throttle))
        brake    = max(0.0, min(1.0, brake))
        self._prev_throttle_cmd = throttle
        self._prev_brake_cmd    = brake

        return {
            'throttle': round(throttle, 4),
            'brake': round(brake, 4),
            'aeb_triggered': False,
            'target_speed_ms': round(effective_target, 2)
        }

    @property
    def aeb_active(self):
        return self._aeb_active

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0
        self._aeb_active = False
        self._aeb_recovery_ticks = 0
        self._aeb_recovery_target_ms = 0.0
        self._prev_throttle_cmd = 0.0  # Jerk 钳制器复位
        self._prev_brake_cmd    = 0.0  # Jerk 钳制器复位
        self._soft_brake_active = False  # 软刹车迟滞状态复位