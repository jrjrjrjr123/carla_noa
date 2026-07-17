#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CARLA NOA - Scenario Subsystem: Weather Manager"""

import carla


class WeatherManager:
    """Manage weather presets and switching."""

    PRESETS = ['sunny', 'rainy', 'dusk', 'night', 'foggy']

    def __init__(self, world, config):
        self.world = world
        self.presets = config.get('weather_presets', {})
        self.current = 'sunny'

    def apply(self, preset_name):
        """Apply a named weather preset."""
        if preset_name not in self.presets:
            preset_name = 'sunny'

        p = self.presets[preset_name]
        weather = carla.WeatherParameters(
            cloudiness=p.get('cloudiness', 0.0),
            precipitation=p.get('precipitation', 0.0),
            sun_altitude_angle=p.get('sun_altitude_angle', 70.0),
            fog_density=p.get('fog_density', 0.0),
            wetness=p.get('wetness', 0.0)
        )
        self.world.set_weather(weather)
        self.current = preset_name

    def cycle_next(self):
        """Cycle to the next preset."""
        idx = self.PRESETS.index(self.current) if self.current in self.PRESETS else 0
        next_idx = (idx + 1) % len(self.PRESETS)
        name = self.PRESETS[next_idx]
        self.apply(name)
        return name

    def reset(self):
        """Reset to default (sunny)."""
        self.apply('sunny')

    def get_current_name(self):
        return self.current

    def get_all_presets(self):
        return list(self.presets.keys())