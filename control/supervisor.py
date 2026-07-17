import math
import time

class OvertakingSupervisor:
    """
    Overtaking Supervisor State Machine.
    Decouples the overtaking intention from the longitudinal and lateral controllers.
    """
    FOLLOW = "FOLLOW"
    PREPARE = "PREPARE"
    OVERTAKE = "OVERTAKE"
    RETURN = "RETURN"

    def __init__(self, config=None):
        self.mode = self.FOLLOW
        self.target_lane = None
        self.overtake_target_s = None
        
        cfg = config.get('control', {}).get('supervisor', {}).get('overtaking', {}) if config else {}
        self.safe_front_margin = cfg.get('safe_front_margin_m', 12.0)
        self.safe_rear_margin = cfg.get('safe_rear_margin_m', 8.0)
        self.prepare_timeout_s = cfg.get('prepare_timeout_s', 3.0)
        self.return_d_threshold = cfg.get('return_d_threshold', 0.5)
        self.lost_fallback_dist_m = cfg.get('lost_fallback_dist_m', 45.0)

    def reset(self):
        self.mode = self.FOLLOW
        self.target_lane = None
        self.overtake_target_s = None

    def update(self, ego_state, obstacles, planner_lc_direction=None, best_d_target=0.0):
        """
        Decision layer: Determines if we are in an overtaking maneuver.
        
        Args:
            ego_state: dict containing 's', 'd', 'speed'
            obstacles: list of fused detections with 'frenet_s', 'frenet_d'
            planner_lc_direction: 'left', 'right', or None
            best_d_target: planned d target from local_planner
        """
        ego_s = ego_state.get('s', 0.0)
        ego_d = ego_state.get('d', 0.0)
        
        if self.mode == self.FOLLOW:
            # 【修复点】：移除 `or abs(best_d_target) > 2.0`。
            # 只有当上一层的规划器（或场景管理）明确下发了向左/向右的换道指令时，才激活超车状态。
            # 本车道内的绕行避障将保持在 FOLLOW 状态，全程保留 ACC 和 AEB。
            if planner_lc_direction in ('left', 'right'):
                self.mode = self.PREPARE
                self.target_lane = planner_lc_direction
                self._prepare_start_time = time.time()
                lead = self._find_lead_vehicle(ego_s, obstacles)
                if lead:
                    self.overtake_target_s = lead.get('frenet_s', ego_s + 15.0)
                else:
                    self.overtake_target_s = ego_s + 15.0

        elif self.mode == self.PREPARE:
            # Started moving laterally — lower threshold (0.4m) for faster transition
            if abs(ego_d) > 0.4:
                self.mode = self.OVERTAKE
            elif hasattr(self, '_prepare_start_time') and (time.time() - self._prepare_start_time > self.prepare_timeout_s):
                # Timeout fallback: if lateral controller is slow, force OVERTAKE
                self.mode = self.OVERTAKE
            elif planner_lc_direction is None and abs(best_d_target) < 1.0:
                self.reset()

        elif self.mode == self.OVERTAKE:
            # Update target's s coordinate if it's still visible in original lane (relative to original path, so d might shift)
            # We just track the closest vehicle in the original lane
            lead = self._find_vehicle_near_s(obstacles, self.overtake_target_s)
            if lead:
                self.overtake_target_s = lead.get('frenet_s', self.overtake_target_s)
            
            distance_past = ego_s - self.overtake_target_s
            if distance_past > self.safe_front_margin or (planner_lc_direction is None and abs(ego_d) < 1.0 and abs(best_d_target) < 1.0):
                self.mode = self.RETURN

        elif self.mode == self.RETURN:
            if abs(ego_d) < self.return_d_threshold:
                self.reset()

        return {
            'mode': self.mode,
            'target_lane': self.target_lane,
            'overtake_target_s': self.overtake_target_s
        }

    def _find_lead_vehicle(self, ego_s, obs_list):
        lead = None
        min_ds = 1e9
        for o in obs_list:
            ds = o.get('frenet_s', 0.0) - ego_s
            # in current lane (we are at d approx 0 before lane change)
            if 0 < ds < min_ds and abs(o.get('frenet_d', 10.0)) < 1.5:
                min_ds = ds
                lead = o
        return lead
        
    def _find_vehicle_near_s(self, obs_list, target_s):
        for o in obs_list:
            if abs(o.get('frenet_s', 0.0) - target_s) < 8.0:
                # original lane vehicle could appear at different d if the reference path shifted
                # but usually it's around d=4.0 or d=-4.0 relative to new path, or we can just ignore d
                return o
        return None

class SystemSupervisor:
    """
    Manages high-level system states: AEB hysteresis lock, NOA crawling, and stuck/auto-reverse logic.
    Decouples these safety overrides from the main loop.
    """
    def __init__(self, config=None):
        self.aeb_hysteresis_lock = 0
        self.obstacle_clear_ticks = 0
        self.max_speed_hold_ticks = 0
        self.noa_crawl_ticks = 0
        
        cfg = config.get('control', {}).get('supervisor', {}).get('system', {}) if config else {}
        self.aeb_hysteresis_lock_ticks = cfg.get('aeb_hysteresis_lock_ticks', 10)
        self.traffic_light_dist_m = cfg.get('traffic_light_dist_m', 3.5)
        self.traffic_light_brake = cfg.get('traffic_light_brake', 0.8)
        self.obstacle_front_safe_dist_m = cfg.get('obstacle_front_safe_dist_m', 5.0)
        self.stuck_reverse_count_max = cfg.get('stuck_reverse_count_max', 5)
        self.auto_reverse_release_ticks = cfg.get('auto_reverse_release_ticks', 14)
        self.crawl_target_speed_ms = cfg.get('crawl_target_speed_ms', 1.5)
        self.crawl_throttle_limit = cfg.get('crawl_throttle_limit', 0.22)
        self.crawl_brake_limit = cfg.get('crawl_brake_limit', 0.18)
        
        # Auto-reverse tracking
        self.auto_reversing = False
        self.auto_reverse_release_ticks_counter = 0
        self.auto_reverse_release_speed_ms = 0.0
        self.stuck_reverse_count = 0
        self.stuck_first_detected = 0.0
        self.stuck_permanent_stop = False
        self.stuck_loc_x = None
        self.stuck_loc_y = None

    def reset(self):
        """场景切换时清除所有累积状态"""
        self.aeb_hysteresis_lock = 0
        self.obstacle_clear_ticks = 0
        self.max_speed_hold_ticks = 0
        self.noa_crawl_ticks = 0
        self.auto_reversing = False
        self.auto_reverse_release_ticks_counter = 0
        self.auto_reverse_release_speed_ms = 0.0
        self.stuck_reverse_count = 0
        self.stuck_first_detected = 0.0
        self.stuck_permanent_stop = False
        self.stuck_loc_x = None
        self.stuck_loc_y = None

    def step(self, is_aeb, throttle, brake, steer, target_speed_override, 
             ego_speed_ms, ego_loc, ego_yaw_rad, fused_detections, carla_map, 
             route_pending, mode_is_noa, cfg_max_speed_ms, light_state, light_dist):
        import carla
        
        takeover_recommended = False
        dashboard_msg = None
        dashboard_level = 'info'

        # 1. AEB Hysteresis Lock (Level 1)
        if is_aeb:
            throttle = 0.0
            brake = 1.0
            self.obstacle_clear_ticks = 0
            self.max_speed_hold_ticks = 0
            self.aeb_hysteresis_lock = self.aeb_hysteresis_lock_ticks
        elif self.aeb_hysteresis_lock > 0:
            self.aeb_hysteresis_lock -= 1
            _front_safe = True
            for obs in fused_detections:
                obs_x_h = obs.get('x', 0)
                obs_y_h = obs.get('y', 0)
                dx_h = obs_x_h - ego_loc.x
                dy_h = obs_y_h - ego_loc.y
                x_local_h = dx_h * math.cos(ego_yaw_rad) + dy_h * math.sin(ego_yaw_rad)
                y_local_h = -dx_h * math.sin(ego_yaw_rad) + dy_h * math.cos(ego_yaw_rad)
                if x_local_h > 0 and x_local_h < self.obstacle_front_safe_dist_m and abs(y_local_h) < 1.5:
                    _front_safe = False
                    break
            if not _front_safe:
                self.aeb_hysteresis_lock = self.aeb_hysteresis_lock_ticks
                throttle = 0.0
                brake = max(brake, 0.6)
            else:
                throttle = min(throttle, 0.2)
                brake = max(brake, 0.1)

        # 2. Traffic Light (Level 3)
        if light_state in ('red', 'yellow') and light_dist < self.traffic_light_dist_m:
            throttle = 0.0
            brake = max(brake, self.traffic_light_brake)
            self.obstacle_clear_ticks = 0

        # 3. Obstacle Confirmation
        front_dist = 999.0
        front_confirm_ticks = 0
        nearby_confirm_ticks = 0
        ego_wp = None
        if carla_map:
            try:
                ego_wp = carla_map.get_waypoint(ego_loc)
            except Exception:
                pass

        if carla_map and ego_wp:
            for obs in fused_detections:
                obs_x = obs.get('x', 0)
                obs_y = obs.get('y', 0)
                obs_wp = carla_map.get_waypoint(carla.Location(x=obs_x, y=obs_y, z=ego_loc.z))
                if obs_wp and obs_wp.road_id == ego_wp.road_id:
                    if obs_wp.lane_id * ego_wp.lane_id < 0:
                        continue
                    dx = obs_x - ego_loc.x
                    dy = obs_y - ego_loc.y
                    x_local = dx * math.cos(ego_yaw_rad) + dy * math.sin(ego_yaw_rad)
                    y_local = -dx * math.sin(ego_yaw_rad) + dy * math.cos(ego_yaw_rad)
                    if obs_wp.lane_id == ego_wp.lane_id and x_local > 0:
                        dist = obs.get('distance', 999.0)
                        front_dist = min(front_dist, dist)
                        if dist < 7.0:
                            front_confirm_ticks += 1
                        if dist < 10.0:
                            nearby_confirm_ticks += 1
                    elif abs(y_local) <= 1.4 and x_local > 0:
                        if obs.get('distance', 999.0) < 6.0:
                            nearby_confirm_ticks += 1

        junction_crawl = mode_is_noa and (route_pending or nearby_confirm_ticks >= 3)

        # 4. Stuck Reset & Reversing
        # 【新增】人工接管复位：如果车辆已经离开死锁位置超过5米，无条件复位死锁状态
        if self.stuck_permanent_stop and self.stuck_loc_x is not None:
            dist_moved = math.hypot(ego_loc.x - self.stuck_loc_x, ego_loc.y - self.stuck_loc_y)
            if dist_moved > 5.0:
                self.stuck_reverse_count = 0
                self.stuck_first_detected = 0.0
                self.stuck_permanent_stop = False
                self.stuck_loc_x = None
                self.stuck_loc_y = None
                self.auto_reversing = False

        if front_dist > 10.0 and front_confirm_ticks == 0:
            self.obstacle_clear_ticks += 1
            if self.obstacle_clear_ticks > 200:
                self.stuck_reverse_count = 0
                self.stuck_first_detected = 0.0
                self.stuck_permanent_stop = False
                self.stuck_loc_x = None
                self.stuck_loc_y = None
                self.auto_reversing = False

        if self.stuck_permanent_stop:
            throttle = 0.0
            brake = 1.0
            steer = 0.0
            takeover_recommended = True
            dashboard_msg = "Stuck: Takeover Required!"
            dashboard_level = 'error'

        elif not self.auto_reversing:
            if is_aeb and ego_speed_ms < 0.15 and front_dist < 3.5 and front_confirm_ticks >= 2:
                now_ts = time.time()
                if self.stuck_reverse_count >= self.stuck_reverse_count_max:
                    self.stuck_permanent_stop = True
                    self.stuck_loc_x = ego_loc.x
                    self.stuck_loc_y = ego_loc.y
                else:
                    self.auto_reversing = True
                    self.auto_reverse_release_ticks_counter = 0
                    self.auto_reverse_release_speed_ms = 0.0
                    if self.stuck_first_detected == 0.0:
                        self.stuck_first_detected = now_ts

        if self.auto_reversing:
            if front_dist > 5.5 and front_confirm_ticks == 0:
                self.auto_reversing = False
                self.stuck_reverse_count += 1
                self.auto_reverse_release_ticks_counter = self.auto_reverse_release_ticks
                self.auto_reverse_release_speed_ms = min(3.0, max(1.0, ego_speed_ms + 0.8))
            else:
                reverse_throttle = 0.30
                if front_dist < 1.8:
                    reverse_throttle = 0.40
                elif front_dist < 2.6:
                    reverse_throttle = 0.34
                throttle = reverse_throttle
                brake = 0.0
                if self.stuck_reverse_count >= 3:
                    steer = 0.15 if self.stuck_reverse_count % 2 == 0 else -0.15
                else:
                    steer = 0.0
                self.obstacle_clear_ticks = 0
                dashboard_msg = f"Auto-Reverse [{self.stuck_reverse_count}/5]: {front_dist:.1f}m"
                dashboard_level = 'warning'

        elif self.auto_reverse_release_ticks_counter > 0:
            self.auto_reverse_release_ticks_counter -= 1
            if self.auto_reverse_release_speed_ms > 0:
                if target_speed_override is None:
                    target_speed_override = self.auto_reverse_release_speed_ms
                else:
                    target_speed_override = min(target_speed_override, self.auto_reverse_release_speed_ms)
            throttle = min(throttle, 0.14)
            brake = max(brake, 0.20)
            steer = 0.0
            if self.auto_reverse_release_ticks_counter <= 0:
                self.auto_reverse_release_speed_ms = 0.0

        elif junction_crawl:
            crawl_target = self.crawl_target_speed_ms if front_dist < 999.0 else 2.0
            if nearby_confirm_ticks >= 3:
                crawl_target = min(crawl_target, 1.2)
            self.noa_crawl_ticks = min(20, max(self.noa_crawl_ticks + 1, 4))
            self.noa_crawl_speed_ms = crawl_target
            self.obstacle_clear_ticks = 0
            self.max_speed_hold_ticks = 0
            if target_speed_override is None:
                target_speed_override = crawl_target
            else:
                target_speed_override = min(target_speed_override, crawl_target)
            throttle = min(throttle, self.crawl_throttle_limit)
            brake = min(brake, self.crawl_brake_limit)
            dashboard_msg = f"NOA Crawl: {crawl_target:.1f}m/s"
            dashboard_level = 'info'

        else:
            if front_dist > 8.0 and nearby_confirm_ticks == 0 and not is_aeb:
                self.obstacle_clear_ticks = min(8, self.obstacle_clear_ticks + 1)
            else:
                self.obstacle_clear_ticks = 0
            self.noa_crawl_ticks = max(0, self.noa_crawl_ticks - 1)
            if target_speed_override is not None and target_speed_override < cfg_max_speed_ms and self.obstacle_clear_ticks >= 3:
                target_speed_override = min(cfg_max_speed_ms, target_speed_override + 1.0)
                self.max_speed_hold_ticks = max(self.max_speed_hold_ticks, 3)

        return {
            'throttle': throttle,
            'brake': brake,
            'steer': steer,
            'target_speed_override': target_speed_override,
            'takeover_recommended': takeover_recommended,
            'dashboard_msg': dashboard_msg,
            'dashboard_level': dashboard_level,
            'auto_reversing': self.auto_reversing
        }
