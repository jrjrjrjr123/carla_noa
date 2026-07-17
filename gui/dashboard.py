#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CARLA NOA - GUI: Main Dashboard (PyGame-based)"""

import pygame
import numpy as np
import psutil
from gui.overlay import OverlayRenderer


class Dashboard:
    """Main PyGame dashboard: left panel + sensor viewport + status bar."""

    # Cyberpunk / Modern Dark Theme
    DEFAULT_BG = (18, 20, 28)         # Deep blue-grey background
    DEFAULT_PANEL = (28, 32, 45)      # Slightly lighter panel background
    DEFAULT_TEXT = (240, 245, 255)    # Crisp white text
    DEFAULT_ACCENT = (0, 240, 255)    # Neon Cyan
    DEFAULT_WARN = (255, 170, 0)      # Vibrant Orange
    DEFAULT_ERR = (255, 50, 80)       # Neon Red
    DEFAULT_SUCCESS = (57, 255, 20)   # Neon Green

    def __init__(self, config):
        self.cfg = config
        self.width = config.get('window_width', 1280)
        self.height = config.get('window_height', 720)
        self.panel_width = config.get('panel_width', 280)
        self.status_bar_height = config.get('status_bar_height', 40)
        # 【修改点】：动态计算右侧剩余空间的绝对宽高，使其填满右侧
        self.viewport_width = self.width - self.panel_width - 30  # 1280 - 280 - 30 = 970
        self.viewport_height = self.height - self.status_bar_height - 20  # 720 - 40 - 20 = 660
        self.fps = config.get('fps', 30)

        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height),
                                              pygame.HWSURFACE | pygame.DOUBLEBUF)
        pygame.display.set_caption("CARLA NOA Control Console")
        self.clock = pygame.time.Clock()

        self.sensor_surface = None
        self.camera_size = (self.viewport_width, self.viewport_height)
        self.overlay = OverlayRenderer(self.viewport_width, self.viewport_height)
        self._init_debug_surface()

        self.status_msg = "System Ready"
        self.status_color = self.DEFAULT_SUCCESS
        self.system_mode = "STANDBY"
        
        self.traffic_active = False
        self.traffic_btn_rect = None

        # Modern Fonts
        font_name = "segoeui" if pygame.font.match_font("segoeui") else "arial"
        self.font_small = pygame.font.SysFont(font_name, 14, bold=False)
        self.font_normal = pygame.font.SysFont(font_name, 18, bold=True)
        self.font_large = pygame.font.SysFont(font_name, 26, bold=True)
        self.font_title = pygame.font.SysFont(font_name, 32, bold=True)

    def _init_debug_surface(self):
        img = np.random.randint(0, 255, (self.viewport_height, self.viewport_width, 3), dtype='uint8')
        self.sensor_surface = pygame.surfarray.make_surface(img.swapaxes(0, 1))

    def set_sensor_image(self, camera_data):
        """Update the sensor image from CARLA camera callback."""
        if camera_data is None:
            return
        img = np.frombuffer(camera_data.raw_data, dtype=np.uint8)
        img = img.reshape((camera_data.height, camera_data.width, 4))
        img = img[:, :, :3]
        img = img[:, :, ::-1]  # BGRA -> RGB
        self.sensor_surface = pygame.surfarray.make_surface(img.swapaxes(0, 1))

    def update_status(self, msg, level='info'):
        self.status_msg = msg
        if level == 'error':
            self.status_color = self.DEFAULT_ERR
        elif level == 'warning':
            self.status_color = self.DEFAULT_WARN
        else:
            self.status_color = self.DEFAULT_SUCCESS

    def set_mode(self, mode):
        self.system_mode = mode

    def render(self, detections=None, trajectory=None, camera_transform=None,
               weather_name='', ego_speed=0, target_speed=0, aeb_active=False,
               light_state='unknown', light_distance=-1, collision_alert=False,
               blind_spot_active=False, rear_vehicle_warning=False, rear_vehicle_distance=0.0,
               yolo_time=0.0, frame_time=0.0):
        """Main render call each frame."""
        self.screen.fill(self.DEFAULT_BG)

        # --- Sensor Viewport (center) ---
        # --- Sensor Viewport (完全靠右铺满) ---
        panel_x = 15
        vp_x = panel_x + self.panel_width + 15
        vp_y = 15
        
        # Viewport with rounded corners (Cyberpunk frame)
        if self.sensor_surface:
            import cv2
            arr = pygame.surfarray.pixels3d(self.sensor_surface)
            arr = arr.swapaxes(0, 1)
            scaled_arr = cv2.resize(arr, (self.viewport_width, self.viewport_height), interpolation=cv2.INTER_LINEAR)
            scaled_arr = scaled_arr.swapaxes(0, 1)
            scaled = pygame.surfarray.make_surface(scaled_arr)
        else:
            scaled = pygame.Surface((self.viewport_width, self.viewport_height))
            scaled.fill((10, 10, 10))
            
        # Draw a sleek border around viewport
        pygame.draw.rect(self.screen, self.DEFAULT_ACCENT, (vp_x - 2, vp_y - 2, self.viewport_width + 4, self.viewport_height + 4), 2, border_radius=12)
        
        # We can't easily rounded-corner a Surface in pure pygame without masks, so we leave the image square 
        # but the border gives it a framed look.
        self.screen.blit(scaled, (vp_x, vp_y))

        # Overlays on viewport
        overlay_surf = scaled.copy()
        if detections:
            self.overlay.draw_detections(overlay_surf, detections)
        
        # 【已注释】关闭局部轨迹线在 PyGame 画布上的渲染
        #if trajectory and camera_transform:
        #    self.overlay.draw_trajectory(overlay_surf, trajectory, camera_transform, self.camera_size)
        
        
        self.screen.blit(overlay_surf, (vp_x, vp_y))

        # --- DOW / Blind Spot Warning ---
        if blind_spot_active:
            import time
            if int(time.time() * 4) % 2 == 0:  # Flashing effect
                warn_text = ">> SIDE VEHICLE WARNING <<"
                warn_surf = self.font_large.render(warn_text, True, self.DEFAULT_WARN)
                warn_rect = warn_surf.get_rect(center=(vp_x + self.viewport_width // 2, vp_y + 80))
                bg_rect = warn_rect.inflate(20, 10)
                pygame.draw.rect(self.screen, (50, 0, 0), bg_rect)
                pygame.draw.rect(self.screen, self.DEFAULT_WARN, bg_rect, 2)
                self.screen.blit(warn_surf, warn_rect)

        # --- Rear Vehicle Warning ---
        if rear_vehicle_warning:
            import time
            if int(time.time() * 4) % 2 == 0:  # Flashing effect
                warn_text = f">> REAR VEHICLE WARNING ({rear_vehicle_distance:.1f}m) <<"
                warn_surf = self.font_large.render(warn_text, True, self.DEFAULT_WARN)
                warn_rect = warn_surf.get_rect(center=(vp_x + self.viewport_width // 2, vp_y + 130))
                bg_rect = warn_rect.inflate(20, 10)
                pygame.draw.rect(self.screen, (0, 0, 50), bg_rect)
                pygame.draw.rect(self.screen, (0, 200, 255), bg_rect, 2)
                self.screen.blit(warn_surf, warn_rect)

        # --- Traffic Light Monitor ---
        self.overlay.draw_signal_monitor(
            self.screen, vp_x + self.viewport_width - 75, vp_y + 10, 60, 120,
            light_state, light_distance)

        # --- Left Panel ---
        self._draw_panel(weather_name, ego_speed, target_speed, aeb_active, yolo_time, frame_time)

        # --- Status Bar (bottom) ---
        self._draw_status_bar(collision_alert)

        pygame.display.flip()

    def _draw_panel(self, weather, ego_speed, target_speed, aeb_active, yolo_time=0.0, frame_time=0.0):
        panel_x = 15
        panel_y = 15
        panel_h = self.height - self.status_bar_height - 30

        # Drop shadow for panel
        shadow_rect = pygame.Rect(panel_x + 5, panel_y + 5, self.panel_width, panel_h)
        pygame.draw.rect(self.screen, (10, 10, 15), shadow_rect, border_radius=16)

        # Panel background (Glassmorphism solid approximation)
        panel_rect = pygame.Rect(panel_x, panel_y, self.panel_width, panel_h)
        pygame.draw.rect(self.screen, self.DEFAULT_PANEL, panel_rect, border_radius=16)
        # Neon Border
        pygame.draw.rect(self.screen, (60, 70, 90), panel_rect, 2, border_radius=16)

        y = panel_y + 20
        # Title
        self._label("AUTOPILOT OS", panel_x + 20, y, self.font_title, self.DEFAULT_ACCENT)
        y += 45

        # Separator line
        pygame.draw.line(self.screen, (60, 70, 90), (panel_x + 20, y), (panel_x + self.panel_width - 20, y), 1)
        y += 15

        # Mode
        mode_color = self.DEFAULT_SUCCESS if self.system_mode == "NOA" else self.DEFAULT_WARN
        self._label(f"SYS_MODE: {self.system_mode}", panel_x + 20, y, self.font_large, mode_color)
        y += 40

        # Weather
        self._label(f"Weather: {weather}", panel_x + 15, y, self.font_small, self.DEFAULT_TEXT)
        y += 25

        # Speed
        self._label(f"Speed: {ego_speed:.1f} km/h", panel_x + 15, y, self.font_normal, self.DEFAULT_TEXT)
        y += 22
        self._label(f"Target: {target_speed:.1f} km/h", panel_x + 15, y, self.font_small, (180, 180, 180))
        y += 30

        # AEB status
        aeb_color = self.DEFAULT_ERR if aeb_active else self.DEFAULT_SUCCESS
        self._label(f"AEB: {'ACTIVE!' if aeb_active else 'Standby'}", panel_x + 15, y, self.font_normal, aeb_color)
        y += 30

        # Performance metrics
        fps = self.clock.get_fps()
        cpu_usage = psutil.cpu_percent()
        ram_usage = psutil.virtual_memory().percent
        self._label(f"FPS: {fps:.1f}   CPU: {cpu_usage:.1f}%", panel_x + 15, y, self.font_small, self.DEFAULT_ACCENT)
        y += 20
        self._label(f"RAM: {ram_usage:.1f}%   GPU: N/A", panel_x + 15, y, self.font_small, self.DEFAULT_ACCENT)
        y += 20
        self._label(f"YOLO: {yolo_time:.1f}ms  Frame: {frame_time:.1f}ms", panel_x + 15, y, self.font_small, self.DEFAULT_ACCENT)
        y += 30

        # Traffic toggle button
        btn_w = self.panel_width - 40
        btn_h = 36
        self.traffic_btn_rect = pygame.Rect(panel_x + 20, y, btn_w, btn_h)
        
        # Cyberpunk Button Styling
        if self.traffic_active:
            btn_bg, btn_border, txt_color = (20, 80, 30), self.DEFAULT_SUCCESS, self.DEFAULT_SUCCESS
            btn_text = "TRAFFIC: ONLINE"
        else:
            btn_bg, btn_border, txt_color = (40, 40, 50), (100, 100, 120), (150, 150, 170)
            btn_text = "TRAFFIC: OFFLINE"
            
        pygame.draw.rect(self.screen, btn_bg, self.traffic_btn_rect, border_radius=8)
        pygame.draw.rect(self.screen, btn_border, self.traffic_btn_rect, 2, border_radius=8)
        
        text_surf = self.font_normal.render(btn_text, True, txt_color)
        text_rect = text_surf.get_rect(center=self.traffic_btn_rect.center)
        self.screen.blit(text_surf, text_rect)
        y += 50

        # Scenario Demo Buttons
        self._label("SCENARIO INJECTOR", panel_x + 20, y, self.font_small, self.DEFAULT_ACCENT)
        pygame.draw.line(self.screen, (60, 70, 90), (panel_x + 20, y+20), (panel_x + self.panel_width - 20, y+20), 1)
        y += 30
        # Simplified to 3 classic scenarios for safety validation
        # Based on Tesla FSD Safety Test criteria
        scenarios = [
            ('AEB Test', 'scenario_aeb'),           # Automatic Emergency Braking
            ('Traffic Light', 'scenario_traffic_light'),  # Traffic Light Recognition
            ('Lane Change', 'scenario_overtake')    # Overtaking / Lane Change
        ]
        self.scenario_btn_rects = {}
        for title, action_id in scenarios:
            btn_rect = pygame.Rect(panel_x + 20, y, btn_w, 28)
            self.scenario_btn_rects[action_id] = btn_rect
            # Cyberpunk slim button
            pygame.draw.rect(self.screen, (30, 35, 50), btn_rect, border_radius=6)
            pygame.draw.rect(self.screen, self.DEFAULT_ACCENT, btn_rect, 1, border_radius=6)
            
            # Text inside button
            surf = self.font_small.render(title.upper(), True, self.DEFAULT_TEXT)
            t_rect = surf.get_rect(center=btn_rect.center)
            self.screen.blit(surf, t_rect)
            y += 38


        # Controls help
        self._label("SYSTEM OVERRIDES", panel_x + 20, y, self.font_small, self.DEFAULT_ACCENT)
        pygame.draw.line(self.screen, (60, 70, 90), (panel_x + 20, y+20), (panel_x + self.panel_width - 20, y+20), 1)
        y += 30
        for key, desc in [('P', 'Toggle NOA'), ('B', 'Birdseye View'), ('1-5', 'Weather'),
                          ('W/A/S/D', 'Manual'), ('R', 'Reset World'),
                          ('Q/ESC', 'Quit')]:
            self._label(f"[{key}] {desc}", panel_x + 20, y, self.font_small, self.DEFAULT_TEXT)
            y += 20

    def _draw_status_bar(self, collision_alert):
        bar_y = self.height - self.status_bar_height
        bar_rect = pygame.Rect(0, bar_y, self.width, self.status_bar_height)

        bg_color = self.DEFAULT_ERR if collision_alert else (40, 40, 50)
        if collision_alert:
            # Flash effect
            import time
            if int(time.time() * 4) % 2 == 0:
                bg_color = (80, 0, 0)

        pygame.draw.rect(self.screen, bg_color, bar_rect)

        prefix = "[COLLISION] " if collision_alert else ""
        status_text = f"{prefix}{self.status_msg}"
        self._label(status_text, 10, bar_y + 10, self.font_small, self.status_color)

    def _label(self, text, x, y, font, color):
        surf = font.render(text, True, color)
        self.screen.blit(surf, (x, y))

    def process_events(self):
        """Return action string from keyboard events. None if no action."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return 'quit'
            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:  # Left click
                    pos = pygame.mouse.get_pos()
                    btn_rect = getattr(self, 'traffic_btn_rect', None)
                    if btn_rect is not None and btn_rect.collidepoint(pos):
                        return 'toggle_traffic'
                    
                    # Check scenario buttons
                    if hasattr(self, 'scenario_btn_rects'):
                        for action_id, rect in self.scenario_btn_rects.items():
                            if rect.collidepoint(pos):
                                return action_id
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                    return 'quit'
                if event.key == pygame.K_p:
                    return 'toggle_noa'
                if event.key == pygame.K_r:
                    return 'reset_world'
                if event.key == pygame.K_1:
                    return 'weather_1'
                if event.key == pygame.K_2:
                    return 'weather_2'
                if event.key == pygame.K_3:
                    return 'weather_3'
                if event.key == pygame.K_4:
                    return 'weather_4'
                if event.key == pygame.K_5:
                    return 'weather_5'
                if event.key == pygame.K_w:
                    return 'manual_forward'
                if event.key == pygame.K_s:
                    return 'manual_brake'
                if event.key == pygame.K_a:
                    return 'manual_left'
                if event.key == pygame.K_d:
                    return 'manual_right'
        return None

    @property
    def delta_time(self):
        return self.clock.tick(self.fps) / 1000.0

    def shutdown(self):
        pygame.quit()