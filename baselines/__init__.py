"""Internal baselines for the weave prototype.

Only training-free comparison methods belong here; none of them is used by the
existing DIVE experiments unless an evaluation script installs it explicitly.
Import ``baselines.tile_dip`` directly to avoid eager side effects.
"""

__all__ = ["tile_dip"]
