"""
@author: Dr. Nobutaka Kuroki (Kobe University)
@title: ComfyUI Frame Step
@description: Step through a VIDEO one frame at a time, delay a frame by one step (z^-1) for frame differencing, and detect the moving area between two frames - teaching nodes for temporal/motion video processing.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]