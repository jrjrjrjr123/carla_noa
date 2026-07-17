#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CARLA NOA - GUI: Overlay Renderer (BoundingBox, trajectory, signals)"""

import pygame
import numpy as np


class OverlayRenderer:
    """Draw bounding boxes, trajectory lines, signal monitor on sensor viewport."""

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.bbox_color = (0, 255, 0)
        self.traj_color = (255, 255, 0)
        self.danger_color = (255, 0, 0)
        self.line_width = 2
        # Modern Font definition
        font_name = "segoeui" if pygame.font.match_font("segoeui") else "arial"
        self.font = pygame.font.SysFont(font_name, 14, bold=True)
        self.font_small = pygame.font.SysFont(font_name, 12, bold=True)

    def draw_detections(self, surface, detections):
        """Draw modern bounding boxes with class name and distance."""
        for det in detections:
            bbox = det.get('bbox')
            if not bbox or len(bbox) < 4:
                continue
                
            ttc = det.get('ttc', 999)
            if ttc < 1.5:
                color = self.danger_color
            elif ttc < 3.0:
                color = (255, 170, 0) # Warning orange
            else:
                color = (0, 240, 255) # Cyan neon
                
            rect = pygame.Rect(bbox[0], bbox[1], bbox[2]-bbox[0], bbox[3]-bbox[1])
            # Draw translucent fill
            overlay = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
            overlay.fill((color[0], color[1], color[2], 30))
            surface.blit(overlay, (rect.x, rect.y))
            # Draw precise border
            pygame.draw.rect(surface, color, rect, 1, border_radius=4)
            # Corner accents
            c_len = min(10, rect.width//4)
            pygame.draw.line(surface, color, (rect.left, rect.top), (rect.left+c_len, rect.top), 2)
            pygame.draw.line(surface, color, (rect.left, rect.top), (rect.left, rect.top+c_len), 2)

            label = f"{det.get('class_name','?').upper()} | {det.get('distance','?')}m"
            text_surf = self.font.render(label, True, (255, 255, 255))
            
            # Label background pill
            bg_rect = text_surf.get_rect(topleft=(bbox[0], max(0, bbox[1]-20)))
            bg_rect.inflate_ip(8, 4)
            pygame.draw.rect(surface, (20, 25, 30), bg_rect, border_radius=4)
            pygame.draw.rect(surface, color, bg_rect, 1, border_radius=4)
            surface.blit(text_surf, (bbox[0] + 4, max(0, bbox[1]-18)))

    def draw_trajectory(self, surface, trajectory, camera_transform, camera_size):
        """Project and draw planned trajectory on the camera view."""
        if not trajectory or len(trajectory) < 2:
            return

        cam_w, cam_h = camera_size
        points = []
        for pt in trajectory:
            if pt is None:
                continue
            # Simple projection: center of camera view = ego forward direction
            px = int(cam_w / 2 + (pt[0] - camera_transform.location.x) * 10)
            py = int(cam_h / 2 + (pt[1] - camera_transform.location.y) * 10)
            px = max(0, min(cam_w - 1, px))
            py = max(0, min(cam_h - 1, py))
            points.append((px, py))

        if len(points) >= 2:
            pygame.draw.lines(surface, self.traj_color, False, points, self.line_width)

    def draw_signal_monitor(self, surface, x, y, w, h, light_state, distance):
        """Draw a modern traffic light monitor panel."""
        panel_rect = pygame.Rect(x, y, w, h)
        
        # Cyberpunk translucent panel
        panel_surface = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(panel_surface, (20, 25, 30, 200), panel_surface.get_rect(), border_radius=10)
        surface.blit(panel_surface, (x, y))
        pygame.draw.rect(surface, (60, 70, 90), panel_rect, 1, border_radius=10)

        colors_off = {'red': (60, 20, 20), 'yellow': (60, 60, 20), 'green': (20, 60, 20)}
        colors_on = {'red': (255, 50, 80), 'yellow': (255, 200, 0), 'green': (57, 255, 20)}

        for i, state in enumerate(['red', 'yellow', 'green']):
            cy = y + 15 + i * ((h-20) // 3)
            cr = 10
            is_on = (state == light_state)
            color = colors_on[state] if is_on else colors_off[state]
            
            # Draw glow if on
            if is_on:
                pygame.draw.circle(surface, (color[0], color[1], color[2], 100), (x + w // 2, cy), cr + 4)
                
            pygame.draw.circle(surface, color, (x + w // 2, cy), cr)
            pygame.draw.circle(surface, (255, 255, 255) if is_on else (40, 40, 50), (x + w // 2, cy), cr, 1)

        dist_text = self.font_small.render(f"{distance:.1f}m" if distance > 0 else "---", True, (200, 200, 220))
        dist_rect = dist_text.get_rect(center=(x + w // 2, y + h - 15))
        surface.blit(dist_text, dist_rect)
