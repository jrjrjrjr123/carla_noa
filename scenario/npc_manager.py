#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CARLA NOA - Scenario Subsystem: NPC Manager"""

import random
import carla


class NPCManager:
    """Manage spawning and cleanup of NPC vehicles and pedestrians."""

    def __init__(self, world, client, config):
        self.world = world
        self.client = client
        self.config = config
        self.max_vehicles = config.get('max_vehicles', 30)
        self.max_walkers = config.get('max_walkers', 20)
        self.seed = config.get('seed', 42)
        self.npc_vehicles = []
        self.npc_walkers = []
        self.walker_controllers = []
        self._ghost_car = None
        self._ghost_triggered = False
        self._current_scenario = None
        random.seed(self.seed)

    def tick(self, ego_transform):
        """Dynamic updates for active scenarios."""
        if self._current_scenario == 'scenario_aeb' and self._ghost_car:
            dist = ego_transform.location.distance(self._ghost_car.get_location())
            if dist < 18.0 and not self._ghost_triggered:
                self._ghost_triggered = True
                # Shoot the car out perpendicularly at higher speed for more dramatic effect
                import math
                yaw_rad = math.radians(self._ghost_car.get_transform().rotation.yaw)
                vel = carla.Vector3D(x=10.0 * math.cos(yaw_rad), y=10.0 * math.sin(yaw_rad), z=0)
                self._ghost_car.set_target_velocity(vel)
                # Keep it moving
                self._ghost_car.apply_control(carla.VehicleControl(throttle=0.8, steer=0.0))

    def spawn_vehicles(self, count=None, exclude_transform=None):
        """Spawn NPC vehicles at random spawn points."""
        if count is None:
            count = min(self.max_vehicles, 20)

        bp_lib = self.world.get_blueprint_library()
        vehicle_bps = bp_lib.filter('vehicle.*')
        # Filter to car-like vehicles only
        vehicle_bps = [bp for bp in vehicle_bps if int(bp.get_attribute('number_of_wheels')) == 4]

        spawn_points = self.world.get_map().get_spawn_points()

        if exclude_transform:
            exclude_loc = exclude_transform.location
            spawn_points = [sp for sp in spawn_points
                          if sp.location.distance(exclude_loc) > 15.0]

        random.shuffle(spawn_points)
        batch = []
        for i in range(min(count, len(spawn_points))):
            bp = random.choice(vehicle_bps)
            bp.set_attribute('role_name', 'npc')
            batch.append(carla.command.SpawnActor(bp, spawn_points[i]))

        if batch:
            results = self.client.apply_batch_sync(batch)
            for r in results:
                if not r.error:
                    self.npc_vehicles.append(r.actor_id)

    def spawn_walkers(self, count=None):
        """Spawn pedestrian walkers."""
        if count is None:
            count = min(self.max_walkers, 10)

        bp_lib = self.world.get_blueprint_library()
        walker_bps = bp_lib.filter('walker.pedestrian.*')

        spawn_points = self.world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        controller_bp = bp_lib.find('controller.ai.walker')

        for i in range(min(count, len(spawn_points))):
            spawn_point = spawn_points[i]
            # Offset a bit from spawn point
            spawn_point.location.x += random.uniform(-5, 5)
            spawn_point.location.y += random.uniform(-5, 5)

            bp = random.choice(walker_bps)
            walker = self.world.try_spawn_actor(bp, spawn_point)
            if walker:
                controller = self.world.try_spawn_actor(
                    controller_bp, carla.Transform(), attach_to=walker)
                if controller:
                    self.npc_walkers.append(walker)
                    self.walker_controllers.append(controller)
                    controller.start()
                    controller.go_to_location(
                        spawn_point.location + carla.Location(
                            x=random.uniform(-30, 30),
                            y=random.uniform(-30, 30)))
                    controller.set_max_speed(random.uniform(0.5, 1.5))

    def cleanup(self):
        """Destroy all spawned NPCs completely and safely."""
        # 步骤 1：必须先显式停止所有行人的 AI 控制器
        # 阻止后台寻路线程继续向服务器发送运动指令，切断指令流
        for controller in self.walker_controllers:
            if controller and controller.is_alive:
                try:
                    controller.stop()
                except Exception:
                    pass  # 忽略已失效控制器的异常，确保循环不中断

        # 步骤 2：整合所有需要注销的 Actor ID
        all_actors = self.npc_vehicles + [w.id for w in self.npc_walkers] + [c.id for c in self.walker_controllers]
        
        if all_actors:
            # 步骤 3：核心修正！使用 apply_batch_sync 代替 apply_batch
            # 线程会在此处保持阻塞，直到 CARLA 服务器传回确认信息，确保所有 NPC 资产已完全灰飞烟灭
            self.client.apply_batch_sync([carla.command.DestroyActor(aid) for aid in all_actors])
        
        # 步骤 4：清空本地状态列表，彻底释放引用计数
        self.npc_vehicles = []
        self.npc_walkers = []
        self.walker_controllers = []

    def set_autopilot(self, enable=True):
        """Enable/disable autopilot on all NPC vehicles."""
        for aid in self.npc_vehicles:
            actor = self.world.get_actor(aid)
            if actor:
                actor.set_autopilot(enable)

    def setup_demo_scenario(self, name, ego_transform):
        """Setup a specific demonstration scenario directly in front of the ego vehicle."""
        self.cleanup()  # Clear existing background traffic first

        carla_map = self.world.get_map()
        ego_wp = carla_map.get_waypoint(ego_transform.location)
        if not ego_wp:
            return

        bp_lib = self.world.get_blueprint_library()
        # Use a standard vehicle for consistency
        vehicle_bps = bp_lib.filter('vehicle.audi.etron')
        if not vehicle_bps:
            vehicle_bps = bp_lib.filter('vehicle.*')
        vehicle_bp = vehicle_bps[0]
        vehicle_bp.set_attribute('role_name', 'npc')
        
        batch = []

        if name == 'scenario_aeb':
            # ============================================================
            # 【地狱级鬼探头 AEB 场景 v3】
            # 核心设计：大巴车直接停在自车道正中央，完全堵死前进路线。
            # 自车被迫果断向左变道绕行。就在自车正在变道绕行、驶过大巴车
            # 车头时，一辆隐藏在大巴车右前方盲区的小车突然以 10m/s 的速度
            # 垂直弹射横穿马路！
            # 这完美测试了：
            #   1. 果断变道超车逻辑（大巴堵路 → 必须换道）
            #   2. AEB 紧急制动（变道中遭遇鬼探头 → 必须紧急刹车）
            # ============================================================
            
            # Step 1: 大巴车停在自车正前方 35m 处，占据整个车道
            spawn_wps = ego_wp.next(35.0)
            if spawn_wps:
                t_bus = spawn_wps[0].transform
                t_bus.location.z += 0.5  # 防止与地面碰撞
                # 大巴车就在车道正中央，不偏移！完全堵死前进路线
                
                # Bus blueprint
                bus_bps = list(bp_lib.filter('vehicle.*bus*')) + list(bp_lib.filter('vehicle.*truck*'))
                bus_bp = bus_bps[0] if bus_bps else vehicle_bp
                bus_bp.set_attribute('role_name', 'npc')
                bus_actor = self.world.try_spawn_actor(bus_bp, t_bus)
                if bus_actor:
                    self.npc_vehicles.append(bus_actor.id)
                
                # Step 2: 幽灵车藏在大巴车的右前方盲区
                # 它紧贴大巴车头右侧，被大巴车身完全遮挡
                right_vec = t_bus.get_right_vector()
                fwd_vec = t_bus.get_forward_vector()
                t_car = __import__('carla').Transform(t_bus.location, t_bus.rotation)
                # 大巴车头前方 6m + 右侧偏移 3.5m（完全藏在大巴车身后面）
                t_car.location += __import__('carla').Location(
                    x=fwd_vec.x * 6.0 + right_vec.x * 3.5,
                    y=fwd_vec.y * 6.0 + right_vec.y * 3.5,
                    z=0.0)
                
                # 幽灵车朝左（面向自车变道后的路线），准备垂直弹射
                t_car.rotation.yaw -= 90.0
                
                car_bps = bp_lib.filter('vehicle.audi.etron')
                car_bp = car_bps[0] if car_bps else vehicle_bp
                car_bp.set_attribute('role_name', 'npc')
                
                car_actor = self.world.try_spawn_actor(car_bp, t_car)
                if car_actor:
                    self.npc_vehicles.append(car_actor.id)
                    self._ghost_car = car_actor
                    self._ghost_triggered = False
                    self._current_scenario = 'scenario_aeb'
                
        elif name == 'scenario_overtake':
            # Spawn a slow vehicle 20m ahead, leaving adjacent lanes empty
            spawn_wps = ego_wp.next(20.0)
            if spawn_wps:
                t = spawn_wps[0].transform
                t.location.z += 0.5
                batch.append(carla.command.SpawnActor(vehicle_bp, t))

        elif name == 'scenario_traffic_light':
            # Force the nearest traffic light ahead to RED (no vehicle blocking the path)
            traffic_lights = self.world.get_actors().filter('*traffic_light*')
            min_dist = 150.0
            nearest_light = None
            ego_fwd = ego_transform.get_forward_vector()
            for light in traffic_lights:
                dist = light.get_transform().location.distance(ego_transform.location)
                if dist < min_dist:
                    dx = light.get_transform().location.x - ego_transform.location.x
                    dy = light.get_transform().location.y - ego_transform.location.y
                    if (dx * ego_fwd.x + dy * ego_fwd.y) > 0: # Ensure it's ahead
                        min_dist = dist
                        nearest_light = light
            
            if nearest_light:
                nearest_light.set_state(carla.TrafficLightState.Red)
                nearest_light.set_red_time(20.0)
                # Do NOT spawn any vehicle - let the ego vehicle approach the traffic light freely

        elif name == 'scenario_pedestrian':
            # Spawn a pedestrian suddenly crossing the road (jaywalking / ghost probe scenario)
            walker_bps = bp_lib.filter('walker.pedestrian.*')
            if walker_bps:
                walker_bp = random.choice(walker_bps)
                spawn_wps = ego_wp.next(20.0)  # Spawn closer (20m instead of 25m)
                if spawn_wps:
                    t_walk = spawn_wps[0].transform
                    right_vec = t_walk.get_right_vector()
                    # Start very close to the lane center to simulate sudden appearance
                    t_walk.location += carla.Location(x=right_vec.x * 0.8, y=right_vec.y * 0.8, z=0.5)
                    walker = self.world.try_spawn_actor(walker_bp, t_walk)
                    if walker:
                        self.npc_walkers.append(walker)
                        controller_bp = bp_lib.find('controller.ai.walker')
                        controller = self.world.try_spawn_actor(controller_bp, carla.Transform(), attach_to=walker)
                        if controller:
                            self.walker_controllers.append(controller)
                            controller.start()
                            # Cross to the opposite side quickly
                            target_loc = t_walk.location - carla.Location(x=right_vec.x * 10.0, y=right_vec.y * 10.0)
                            controller.go_to_location(target_loc)
                            # Higher speed to simulate sudden dash across the road
                            controller.set_max_speed(2.5)  # Faster crossing speed

        elif name == 'scenario_obstacle':
            # Spawn a vehicle parked parallel to the lane, offset 1.0m to the right
            # (simulates a temporarily stopped vehicle partially occupying the lane)
            # Radar reflections are concentrated, giving the planner a clean bypass path on the left.
            spawn_wps = ego_wp.next(25.0)
            if spawn_wps:
                t_obs = spawn_wps[0].transform
                right_vec = t_obs.get_right_vector()
                t_obs.location += carla.Location(x=right_vec.x * 1.0, y=right_vec.y * 1.0, z=0.5)
                # No yaw rotation - vehicle stays parallel to the lane
                batch.append(carla.command.SpawnActor(vehicle_bp, t_obs))

        # Apply batch to spawn vehicles
        if batch:
            results = self.client.apply_batch_sync(batch)
            for r in results:
                if not r.error:
                    self.npc_vehicles.append(r.actor_id)

        # Post-process for specific scenarios
        if name == 'scenario_overtake' and self.npc_vehicles:
            try:
                tm = self.client.get_trafficmanager()
                actor = self.world.get_actor(self.npc_vehicles[-1])
                if actor:
                    actor.set_autopilot(True)
                    tm.vehicle_percentage_speed_difference(actor, 90.0) # Drive extremely slowly (10% of speed limit) — effectively blocking the lane
            except Exception:
                pass