"""Sensor configurations for 1/10 scale vehicle RL environment."""

from .mid360_pattern import mid360_pattern, mid360_full_pattern

# The following require Isaac Sim runtime (omni.kit).
# Import them only when running inside Isaac Sim:
#   from sensors.mid360_pattern_cfg import Mid360PatternCfg
#   from sensors.sensor_cfg import MID360_RAYCASTER_CFG, FRONT_CAMERA_CFG
