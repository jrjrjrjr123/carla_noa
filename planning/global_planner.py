#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# pyright: reportOptionalMemberAccess=false
"""CARLA NOA - Planning Subsystem: Global Path Planner

Wraps CARLA's official GlobalRoutePlanner (A* on the road topology graph)
instead of a hand‑written A*.  This gives correct junction handling,
lane‑change links, and compatibility with every CARLA map out of the box.

Reference: carla_simulator_Chinese-master/proj/rabbit2_visualize_route.py
"""

import math
import carla
from agents.navigation.global_route_planner import GlobalRoutePlanner as CARLARoutePlanner
from agents.tools.misc import draw_waypoints


class GlobalPlanner:
    """Global path planner using CARLA's official GlobalRoutePlanner."""

    def __init__(self, world, resolution=2.0):
        self.world = world
        self.resolution = resolution
        self.map = world.get_map()
        self._grp = CARLARoutePlanner(self.map, resolution)

    def plan(self, start_location, goal_location):
        """
        Plan global path from start to goal.
        Args:
            start_location: carla.Location
            goal_location: carla.Location
        Returns:
            list of carla.Waypoint: path waypoints
        """
        try:
            route = self._grp.trace_route(start_location, goal_location)
            if not route:
                return []
            
            # Extract x, y points
            points = [(wp.transform.location.x, wp.transform.location.y) for wp, _ in route]
            if len(points) < 4:
                return [wp for wp, _ in route]  # Too few points to spline
                
            # Remove duplicates for spline
            unique_points = [points[0]]
            for p in points[1:]:
                if math.hypot(p[0] - unique_points[-1][0], p[1] - unique_points[-1][1]) > 0.1:
                    unique_points.append(p)
                    
            if len(unique_points) < 4:
                return [wp for wp, _ in route]
                
            import numpy as np
            from scipy.interpolate import splprep, splev
            
            x = [p[0] for p in unique_points]
            y = [p[1] for p in unique_points]
            
            # Calculate spline
            tck, u_spline = splprep([x, y], s=1.0)
            
            # Calculate total length to create equal distance points
            u_new = np.linspace(0, 1, 1000)
            x_fine_arr, y_fine_arr = splev(u_new, tck)
            x_fine = [float(val) for val in x_fine_arr]  # type: ignore
            y_fine = [float(val) for val in y_fine_arr]  # type: ignore
            
            # Accumulate distance and resample at 0.5m intervals
            dense_waypoints = []
            accum_dist = 0.0
            last_x, last_y = x_fine[0], y_fine[0]

            # Add the first waypoint
            first_wp = self.map.get_waypoint(carla.Location(x=last_x, y=last_y, z=start_location.z))
            if first_wp:
                dense_waypoints.append(first_wp)
            
            for nx, ny in zip(x_fine[1:], y_fine[1:]):
                dist = math.hypot(nx - last_x, ny - last_y)
                accum_dist += dist
                if accum_dist >= 0.5:
                    wp = self.map.get_waypoint(carla.Location(x=nx, y=ny, z=start_location.z))
                    if wp:
                        dense_waypoints.append(wp)
                    accum_dist = 0.0
                last_x, last_y = nx, ny
                
            return dense_waypoints
        except Exception as e:
            print(f"Global planner error: {e}")
            return []

    def plan_with_options(self, start_location, goal_location):
        """
        Plan global path and return (Waypoint, RoadOption) tuples.
        Useful for lane‑change decision making.
        Args:
            start_location: carla.Location
            goal_location: carla.Location
        Returns:
            list of (carla.Waypoint, RoadOption)
        """
        try:
            return self._grp.trace_route(start_location, goal_location)
        except Exception:
            return []

    def get_waypoint_list(self, start_location, goal_location, max_length=500):
        """Get a flat list of waypoints from start to goal."""
        path = self.plan(start_location, goal_location)
        if len(path) > max_length:
            path = path[:max_length]
        return path

    def visualize_route(self, waypoints, life_time=10.0):
        """Draw waypoints in the CARLA world for debugging."""
        if waypoints:
            draw_waypoints(self.world, waypoints)
