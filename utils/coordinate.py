#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CARLA NOA - Utils: Coordinate Transformations (Frenet ↔ Cartesian)"""

import math
import numpy as np


def cartesian_to_frenet(x, y, reference_path):
    """Convert Cartesian (x, y) to Frenet (s, d) using reference path of (x, y, yaw) tuples."""
    if not reference_path or len(reference_path) < 2:
        return 0.0, 0.0

    best_s, best_d, best_dist = 0.0, 0.0, float('inf')
    arc_length = 0.0

    for i in range(len(reference_path)):
        rx, ry, ryaw = reference_path[i]

        if i > 0:
            px, py, _ = reference_path[i - 1]
            arc_length += math.sqrt((rx - px)**2 + (ry - py)**2)

        dx, dy = x - rx, y - ry
        dist = math.sqrt(dx**2 + dy**2)
        if dist < best_dist:
            best_dist = dist
            best_s = arc_length
            cyaw = math.cos(ryaw)
            syaw = math.sin(ryaw)
            best_d = -dx * syaw + dy * cyaw

    return best_s, best_d


def frenet_to_cartesian(s, d, reference_path):
    """Convert Frenet (s, d) back to Cartesian (x, y) using reference path."""
    if not reference_path:
        return None

    arc_length = 0.0
    for i in range(len(reference_path)):
        rx, ry, ryaw = reference_path[i]
        if i > 0:
            px, py, _ = reference_path[i - 1]
            arc_length += math.sqrt((rx - px)**2 + (ry - py)**2)
        if arc_length >= s or i == len(reference_path) - 1:
            rx, ry, ryaw = reference_path[i]
            cyaw = math.cos(ryaw)
            syaw = math.sin(ryaw)
            x = rx + d * syaw
            y = ry - d * cyaw
            return float(x), float(y)

    return None


def waypoints_to_ref_path(waypoints):
    """Convert CARLA Waypoint list to reference path tuples (x, y, yaw)."""
    path = []
    for wp in waypoints:
        t = wp.transform if hasattr(wp, 'transform') else wp
        loc = t.location if hasattr(t, 'location') else t
        rot = t.rotation if hasattr(t, 'rotation') else None
        yaw = math.radians(rot.yaw) if rot else 0.0
        path.append((loc.x, loc.y, yaw))
    return path


def compute_ttc(ego_location, ego_velocity, obstacle_location, obstacle_velocity):
    """Compute Time-To-Collision between ego and an obstacle."""
    dx = obstacle_location.x - ego_location.x
    dy = obstacle_location.y - ego_location.y
    dist = math.sqrt(dx**2 + dy**2)

    dvx = obstacle_velocity.x - ego_velocity.x
    dvy = obstacle_velocity.y - ego_velocity.y
    rel_speed = math.sqrt(dvx**2 + dvy**2)

    if rel_speed < 0.1:
        return float('inf') if dist > 3.0 else 0.0

    return dist / rel_speed


def get_speed(vehicle):
    """Get speed of a CARLA vehicle in m/s."""
    vel = vehicle.get_velocity()
    return math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)


def draw_text(surface, text, pos, font_size=24, color=(255, 255, 255)):
    """Draw text on a Pygame surface."""
    import pygame
    font = pygame.font.SysFont("monospace", font_size)
    lines = text.split('\n')
    x, y = pos
    for line in lines:
        surf = font.render(line, True, color)
        surface.blit(surf, (x, y))
        y += font_size + 4