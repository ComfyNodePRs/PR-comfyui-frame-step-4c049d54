import av
import cv2
import torch

_VIDEO_ON_END_MODES = ["loop", "stop"]


class VideoFrameReader:
    """
    Reads a VIDEO one frame at a time via PyAV's decode() generator - not
    get_components(), which eagerly decodes and holds every frame in memory
    at once (a 640x480/1800-frame clip is already ~6.6GB in ComfyUI's
    float32 pipeline that way).

    `frame_index` (with control_after_generate) drives which frame comes
    back - the same seed-widget pattern as Random Image / core's
    RandomNoise, rather than an IS_CHANGED=NaN trick: the frontend
    auto-increments it after each run, so playing forward is just "hit Run"
    repeatedly, and rewinding is just setting frame_index back to 0 - no
    separate reset control needed.

    Internally the last opened container/decoder is kept around: if
    frame_index is exactly one more than last time (the normal
    control_after_generate case), it just decodes the next frame. Any other
    frame_index (0, a jump, a different video) re-opens the file and decodes
    forward from the start to reach it - there's no true seek here, so
    backward/random jumps are correct but slow, not instant.

    `on_end` picks what happens once frame_index runs past the end:
    "loop" wraps back to frame 0 (good for a Run (Instant) /
    auto-incrementing frame_index loop, where stopping on an error mid-loop
    would be a jarring way for playback to end); "stop" raises a clear
    error instead, for callers that want an explicit signal. Either way,
    the video's actual frame count isn't known up front (PyAV/container
    metadata for it is often unreliable), so it's discovered the first time
    playback actually runs off the end; from then on, frame_index is
    checked/taken modulo that discovered length, so wrapping (and jumping
    near the boundary) is exact.
    """

    def __init__(self):
        self.source = None
        self.container = None
        self.decoder = None
        self.next_index = 0
        self.total_frames = None  # discovered lazily, once playback first hits the end

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "frame_index": ("INT", {"default": 0, "min": 0, "max": 0xffffffff, "control_after_generate": True}),
                "on_end": (_VIDEO_ON_END_MODES, {"default": "loop"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frame",)
    FUNCTION = "execute"
    CATEGORY = "KULab/Video"

    def _open(self, video):
        source = video.get_stream_source()
        self.container = av.open(source)
        stream = next(s for s in self.container.streams if s.type == "video")
        self.decoder = self.container.decode(stream)
        self.source = source
        self.next_index = 0

    def _next_frame(self, video, on_end):
        try:
            frame = next(self.decoder)
        except StopIteration:
            # End of video: now we know its true length.
            self.total_frames = self.next_index
            if on_end == "stop":
                raise ValueError(f'Video ended after {self.total_frames} frames (on_end="stop")')
            self._open(video)  # "loop": wrap back to frame 0
            frame = next(self.decoder)
        self.next_index += 1
        return frame

    def execute(self, video, frame_index, on_end):
        source = video.get_stream_source()
        if self.decoder is None or source != self.source:
            self._open(video)
            self.total_frames = None

        if self.total_frames is not None and frame_index >= self.total_frames:
            if on_end == "stop":
                raise ValueError(
                    f'frame_index {frame_index} is beyond the end of the video '
                    f'({self.total_frames} frames, on_end="stop")'
                )
            target = frame_index % self.total_frames
        else:
            target = frame_index

        if target != self.next_index:
            self._open(video)
            for _ in range(target):
                self._next_frame(video, on_end)

        frame = self._next_frame(video, on_end)

        array = frame.to_ndarray(format="rgb24")  # [H,W,3] uint8
        tensor = torch.from_numpy(array).float() / 255.0
        return (tensor.unsqueeze(0),)


class FrameDelay:
    """
    Outputs the previous IMAGE it received, and stores the current one for
    next time - a one-sample delay (z^-1), the building block for
    frame-to-frame differencing / motion detection.

    Relies on ComfyUI caching node instances by unique_id across separate
    Queue/Run invocations (execution.py: caches.objects.get/set(unique_id)),
    so a plain instance attribute survives between runs, as long as this
    node isn't deleted and re-added to the graph.

    On the very first call there's no previous frame yet; returns an
    all-zero image of the same shape - the standard DSP convention for a
    delay line's zero initial condition - rather than an error.

    IS_CHANGED returns NaN (nan != nan) so ComfyUI always re-runs this node
    instead of replaying its first cached result forever: this node's
    output depends on hidden internal state (call history), not just its
    declared "image" input, so the default "same inputs -> skip re-run"
    caching assumption is wrong here.
    """

    def __init__(self):
        self.previous = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("previous_image",)
    FUNCTION = "execute"
    CATEGORY = "KULab/Video"

    @classmethod
    def IS_CHANGED(cls, image):
        return float("nan")

    def execute(self, image):
        previous = self.previous if self.previous is not None else torch.zeros_like(image)
        self.previous = image
        return (previous,)


_LUMA_WEIGHTS = (0.299, 0.587, 0.114)  # ITU-R BT.601, same as core's Image RGB to YUV


class DetectMovingArea:
    """
    Detects the region that changed between two frames, as a MASK:
    abs(image_a - image_b) -> BT.601 luma (not a naive RGB average, same
    weighting core's Image RGB to YUV uses) -> threshold -> optional
    dilation ("grow"). Bundles the motion-detection pipeline (Image
    Subtract, Image RGB to YUV, Threshold Mask, Apply Morphology) that
    would otherwise take 4+ separate nodes into one convenience node for
    the common case; the individual nodes are still there if you want to
    see or tweak each stage separately.

    `grow` dilates the mask by that many pixels in every direction (kernel
    size 2*grow+1, via max-pooling - equivalent to morphological dilation
    with a square structuring element); grow=0 leaves the mask untouched.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_a": ("IMAGE",),
                "image_b": ("IMAGE",),
                "threshold": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01}),
                "grow": ("INT", {"default": 0, "min": 0, "max": 64, "step": 1}),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "execute"
    CATEGORY = "KULab/Video"

    def execute(self, image_a, image_b, threshold, grow):
        if image_a.shape != image_b.shape:
            raise ValueError(
                f"image_a and image_b must have the same shape, got "
                f"{tuple(image_a.shape)} and {tuple(image_b.shape)}"
            )

        diff = (image_a.float() - image_b.float()).abs()
        r, g, b = diff[..., 0], diff[..., 1], diff[..., 2]
        luma = _LUMA_WEIGHTS[0] * r + _LUMA_WEIGHTS[1] * g + _LUMA_WEIGHTS[2] * b  # [B,H,W]

        mask = (luma > threshold).float()

        if grow > 0:
            kernel_size = 2 * grow + 1
            mask = torch.nn.functional.max_pool2d(
                mask.unsqueeze(1), kernel_size=kernel_size, stride=1, padding=grow
            ).squeeze(1)

        return (mask,)


class CameraCapture:
    """
    Captures a single frame straight from a camera attached to the machine
    running the ComfyUI server, via OpenCV (cv2.VideoCapture) - not the
    browser. Core's Webcam Capture asks the *client* browser for a camera
    (navigator.mediaDevices.getUserMedia) and stacks a live preview and the
    captured-image widget in the node itself, which makes the node quite
    tall; this node just outputs IMAGE like any other source node, so
    previewing is a separate Preview Image node downstream if wanted.

    Note the resulting difference for remote setups: this opens a camera on
    the *server* machine, whereas core's node captures on whichever machine
    the browser is running on. For a local install they're the same
    machine, so it's not a concern.

    Keeps the capture device open across runs (same instance-cache pattern
    as Video Frame Reader) - only reopened if device_index changes. A few
    frames are read and discarded right after opening, since most cameras'
    auto-exposure/auto-white-balance hasn't settled yet on the very first
    frame.

    IS_CHANGED returns NaN so every Queue grabs a fresh frame instead of
    replaying the first cached result.
    """

    _WARMUP_FRAMES = 5

    def __init__(self):
        self.device_index = None
        self.capture = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "device_index": ("INT", {"default": 0, "min": 0, "max": 10, "step": 1}),
                "width": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1}),
                "height": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "execute"
    CATEGORY = "KULab/Video"

    @classmethod
    def IS_CHANGED(cls, device_index, width, height):
        return float("nan")

    def _open(self, device_index):
        if self.capture is not None:
            self.capture.release()
        capture = cv2.VideoCapture(device_index)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open camera {device_index}")
        for _ in range(self._WARMUP_FRAMES):
            capture.read()
        self.capture = capture
        self.device_index = device_index

    def execute(self, device_index, width, height):
        if self.capture is None or device_index != self.device_index:
            self._open(device_index)

        ok, frame = self.capture.read()
        if not ok:
            raise RuntimeError(f"Failed to read a frame from camera {device_index}")

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if width > 0 or height > 0:
            target_w = width if width > 0 else frame.shape[1]
            target_h = height if height > 0 else frame.shape[0]
            frame = cv2.resize(frame, (target_w, target_h))

        tensor = torch.from_numpy(frame).float() / 255.0
        return (tensor.unsqueeze(0),)


NODE_CLASS_MAPPINGS = {
    "KU_VideoFrameReader": VideoFrameReader,
    "KU_FrameDelay": FrameDelay,
    "KU_DetectMovingArea": DetectMovingArea,
    "KU_CameraCapture": CameraCapture,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KU_VideoFrameReader": "Video Frame Reader",
    "KU_FrameDelay": "Frame Delay",
    "KU_DetectMovingArea": "DetectMovingArea",
    "KU_CameraCapture": "Camera Capture",
}