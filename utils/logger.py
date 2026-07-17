#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CARLA NOA - Utils: Logger & CSV Recorder"""

import logging
import csv
import os
import json
from datetime import datetime


class SystemLogger:
    """Centralized logger with file + console output."""

    def __init__(self, config):
        self.level = getattr(logging, config.get('level', 'INFO'), logging.INFO)
        fmt = config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        log_dir = config.get('log_dir', 'outputs/logs')
        os.makedirs(log_dir, exist_ok=True)

        self.logger = logging.getLogger('CARLA_NOA')
        self.logger.setLevel(self.level)

        fh = logging.FileHandler(os.path.join(log_dir, f'run_{datetime.now():%Y%m%d_%H%M%S}.log'))
        fh.setFormatter(logging.Formatter(fmt))
        self.logger.addHandler(fh)

        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter(fmt))
        self.logger.addHandler(ch)

    def info(self, msg):
        self.logger.info(msg)

    def warning(self, msg):
        self.logger.warning(msg)

    def error(self, msg):
        self.logger.error(msg)

    def debug(self, msg):
        self.logger.debug(msg)


class CSVRecorder:
    """Writes structured CSV log tables asynchronously to avoid blocking the main loop."""

    def __init__(self, config):
        csv_cfg = config.get('csv', {})
        self.ego_file = csv_cfg.get('ego_log_file', 'outputs/ego_log.csv')
        self.perc_file = csv_cfg.get('perception_file', 'outputs/perception.csv')

        for f in [self.ego_file, self.perc_file]:
            os.makedirs(os.path.dirname(f), exist_ok=True)

        self._ego_header = ['timestamp', 'pos_x', 'pos_y', 'pos_z', 'speed_ms',
                           'throttle', 'steer', 'brake', 'mode', 'weather', 'aeb_active']
        self._perc_header = ['timestamp', 'frame_id', 'obj_id', 'class', 'rel_dist_m',
                            'rel_vel_ms', 'ttc_s', 'confidence']

        self._ego_rows = []
        self._perc_rows = []
        self._frame_id = 0

    def log_ego(self, timestamp, ego_vehicle, control_cmd, mode, weather, aeb_active):
        loc = ego_vehicle.get_location()
        vel = ego_vehicle.get_velocity()
        speed = (vel.x**2 + vel.y**2 + vel.z**2)**0.5
        self._ego_rows.append([
            timestamp, round(loc.x, 2), round(loc.y, 2), round(loc.z, 2),
            round(speed, 3), control_cmd.get('throttle', 0), round(control_cmd.get('steer', 0), 4),
            control_cmd.get('brake', 0), mode, weather, int(aeb_active)
        ])

    def log_perception(self, timestamp, fused_objects):
        for obj in fused_objects:
            self._perc_rows.append([
                timestamp, self._frame_id, obj.get('id', -1), obj.get('class_name', 'unknown'),
                obj.get('distance', -1), round((obj.get('vx',0)**2 + obj.get('vy',0)**2)**0.5, 2),
                obj.get('ttc', 999), obj.get('confidence', 0)
            ])
        self._frame_id += 1

    def flush(self):
        """Write accumulated rows to disk."""
        if self._ego_rows:
            write_header = not os.path.exists(self.ego_file)
            with open(self.ego_file, 'a', newline='') as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(self._ego_header)
                w.writerows(self._ego_rows)
            self._ego_rows = []

        if self._perc_rows:
            write_header = not os.path.exists(self.perc_file)
            with open(self.perc_file, 'a', newline='') as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(self._perc_header)
                w.writerows(self._perc_rows)
            self._perc_rows = []

    def save(self):
        """Flush and finalize."""
        self.flush()

    def reset(self):
        """Clear buffers and truncate CSV files for fresh data collection."""
        self._ego_rows = []
        self._perc_rows = []
        self._frame_id = 0
        # Truncate files
        for f in [self.ego_file, self.perc_file]:
            if os.path.exists(f):
                with open(f, 'w') as fh:
                    pass  # Empty the file



"""
#测试用到的代码，实际使用时可以删除或注释掉
if __name__ == "__main__":
    # Example usage
    config = {
        'level': 'DEBUG',
        'log_dir': 'carla_noa/outputs/logs',
        'csv': {
            'ego_log_file': 'carla_noa/outputs/ego_log.csv',
            'perception_file': 'carla_noa/outputs/perception.csv'
        }
    }
    logger = SystemLogger(config)
    csv_recorder = CSVRecorder(config)

    logger.info("This is an info message.")
    logger.debug("This is a debug message.")

    # Simulate logging some data
    Loc = type('Loc', (object,), {'x': 1, 'y': 2, 'z': 3})
    Vel = type('Vel', (object,), {'x': 0.5, 'y': 0.5, 'z': 0})

    class EgoVehicle:
        def get_location(self):
            return Loc()

        def get_velocity(self):
            return Vel()

    csv_recorder.log_ego(datetime.now().isoformat(), EgoVehicle(), {'throttle': 0.7, 'steer': 0.1, 'brake': 0}, 'AUTONOMOUS', 'CLEAR', False)
    csv_recorder.log_perception(datetime.now().isoformat(), [{'id': 1, 'class_name': 'vehicle', 'distance': 10, 'vx': -1, 'vy': 0, 'ttc': 10, 'confidence': 0.9}])
    
    csv_recorder.save()
    """