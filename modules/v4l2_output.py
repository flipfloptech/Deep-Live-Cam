"""Linux V4L2 virtual camera (v4l2loopback) discovery and frame writer.

Pure-stdlib + OpenCV/NumPy implementation using Linux V4L2 ioctls directly
(no third-party virtual-camera library or ffmpeg subprocess required).
Safe to import on non-Linux platforms; discovery returns empty lists and
is_supported() returns False.
"""

from __future__ import annotations

import ctypes
import errno
import glob
import os
import re
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]


# ─── V4L2 constants and ioctl encoding (Linux asm-generic/ioctl.h) ───────

_IOC_NRBITS = 8
_IOC_TYPEBITS = 8
_IOC_SIZEBITS = 14
_IOC_DIRBITS = 2

_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = _IOC_NRSHIFT + _IOC_NRBITS
_IOC_SIZESHIFT = _IOC_TYPESHIFT + _IOC_TYPEBITS
_IOC_DIRSHIFT = _IOC_SIZESHIFT + _IOC_SIZEBITS

_IOC_NONE = 0
_IOC_WRITE = 1
_IOC_READ = 2


def _ioc(direction: int, ioc_type: str, nr: int, size: int) -> int:
    return (
        (direction << _IOC_DIRSHIFT)
        | (ord(ioc_type) << _IOC_TYPESHIFT)
        | (nr << _IOC_NRSHIFT)
        | (size << _IOC_SIZESHIFT)
    )


def _ior(ioc_type: str, nr: int, struct_cls: type[ctypes.Structure]) -> int:
    return _ioc(_IOC_READ, ioc_type, nr, ctypes.sizeof(struct_cls))


def _iowr(ioc_type: str, nr: int, struct_cls: type[ctypes.Structure]) -> int:
    return _ioc(_IOC_READ | _IOC_WRITE, ioc_type, nr, ctypes.sizeof(struct_cls))


def fourcc_code(code: str) -> int:
    if len(code) != 4:
        raise ValueError(f"V4L2 fourcc must be 4 ASCII chars, got {code!r}")
    b = code.encode("ascii")
    return b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)


def fourcc_str(val: int) -> str:
    return bytes((val & 0xFF, (val >> 8) & 0xFF, (val >> 16) & 0xFF, (val >> 24) & 0xFF)).decode(
        "ascii", errors="replace"
    )


V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
V4L2_BUF_TYPE_VIDEO_OUTPUT = 2

V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_VIDEO_OUTPUT = 0x00000002
V4L2_CAP_READWRITE = 0x01000000
V4L2_CAP_DEVICE_CAPS = 0x80000000

V4L2_FIELD_NONE = 1
V4L2_COLORSPACE_SRGB = 8

V4L2_PIX_FMT_YUYV = fourcc_code("YUYV")
V4L2_PIX_FMT_YUV420 = fourcc_code("YU12")
V4L2_PIX_FMT_RGB24 = fourcc_code("RGB3")
V4L2_PIX_FMT_BGR24 = fourcc_code("BGR3")
V4L2_PIX_FMT_RGBA32 = fourcc_code("AB24")
V4L2_PIX_FMT_RGB32 = fourcc_code("RGB4")
V4L2_PIX_FMT_BGRA32 = fourcc_code("AR24")
V4L2_PIX_FMT_BGRX32 = fourcc_code("XR24")
V4L2_PIX_FMT_BGR32 = fourcc_code("BGR4")
V4L2_PIX_FMT_UYVY = fourcc_code("UYVY")
V4L2_PIX_FMT_YVYU = fourcc_code("YVYU")


class v4l2_capability(ctypes.Structure):
    _fields_ = [
        ("driver", ctypes.c_char * 16),
        ("card", ctypes.c_char * 32),
        ("bus_info", ctypes.c_char * 32),
        ("version", ctypes.c_uint32),
        ("capabilities", ctypes.c_uint32),
        ("device_caps", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class v4l2_pix_format(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("pixelformat", ctypes.c_uint32),
        ("field", ctypes.c_uint32),
        ("bytesperline", ctypes.c_uint32),
        ("sizeimage", ctypes.c_uint32),
        ("colorspace", ctypes.c_uint32),
        ("priv", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("ycbcr_enc", ctypes.c_uint32),
        ("quantization", ctypes.c_uint32),
        ("xfer_func", ctypes.c_uint32),
    ]


class _v4l2_format_union(ctypes.Union):
    # v4l2_window inside the kernel union holds pointers, giving the union
    # pointer alignment (8 bytes on LP64, 4 bytes on ILP32).
    _fields_ = [
        ("pix", v4l2_pix_format),
        ("_align", ctypes.c_void_p),
        ("raw_data", ctypes.c_uint8 * 200),
    ]


class v4l2_format(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("fmt", _v4l2_format_union),
    ]


class v4l2_fract(ctypes.Structure):
    _fields_ = [
        ("numerator", ctypes.c_uint32),
        ("denominator", ctypes.c_uint32),
    ]


class v4l2_outputparm(ctypes.Structure):
    _fields_ = [
        ("capability", ctypes.c_uint32),
        ("outputmode", ctypes.c_uint32),
        ("timeperframe", v4l2_fract),
        ("extendedmode", ctypes.c_uint32),
        ("writebuffers", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 4),
    ]


class _v4l2_streamparm_union(ctypes.Union):
    _fields_ = [
        ("output", v4l2_outputparm),
        ("raw_data", ctypes.c_uint8 * 200),
    ]


class v4l2_streamparm(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("parm", _v4l2_streamparm_union),
    ]


VIDIOC_QUERYCAP = _ior("V", 0, v4l2_capability)
VIDIOC_G_FMT = _iowr("V", 4, v4l2_format)
VIDIOC_S_FMT = _iowr("V", 5, v4l2_format)
VIDIOC_S_PARM = _iowr("V", 22, v4l2_streamparm)

_VIDEO_NODE_RE = re.compile(r"^/dev/video(\d+)$")

# Supported output fourccs, in preference order.
# YUYV is universally supported by Chromium/WebRTC, Firefox, PipeWire, OBS,
# Zoom, Discord, mpv, and OpenCV.
DEFAULT_PIXEL_FORMATS: Tuple[str, ...] = ("YUYV", "YU12", "RGB3", "BGR3")
SUPPORTED_PIXEL_FORMATS = frozenset(
    ("YUYV", "YU12", "RGB3", "BGR3", "AB24", "RGB4", "AR24", "XR24", "BGR4", "UYVY", "YVYU")
)


def is_supported() -> bool:
    """Return True if Linux V4L2 output is supported on this platform."""
    return sys.platform.startswith("linux") and fcntl is not None


@dataclass(frozen=True)
class V4L2DeviceInfo:
    path: str
    index: int
    card: str
    driver: str
    bus_info: str
    caps: int

    @property
    def is_capture(self) -> bool:
        return bool(self.caps & V4L2_CAP_VIDEO_CAPTURE)

    @property
    def is_output(self) -> bool:
        return bool(self.caps & V4L2_CAP_VIDEO_OUTPUT)

    @property
    def is_loopback(self) -> bool:
        return (
            self.driver.lower() == "v4l2 loopback"
            or "v4l2loopback" in self.bus_info.lower()
        )

    @property
    def display_name(self) -> str:
        return f"{self.card} ({self.path})" if self.card else self.path


def list_video_device_paths() -> List[str]:
    """Return all /dev/videoN paths sorted numerically by N."""
    if not is_supported():
        return []
    matches: List[Tuple[int, str]] = []
    for path in glob.glob("/dev/video*"):
        m = _VIDEO_NODE_RE.match(path)
        if m:
            matches.append((int(m.group(1)), path))
    matches.sort(key=lambda item: item[0])
    return [path for _, path in matches]


def _decode_cstr(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()


def query_device(path: str) -> Optional[V4L2DeviceInfo]:
    """Query V4L2 capabilities for a single /dev/videoN node."""
    if not is_supported():
        return None
    m = _VIDEO_NODE_RE.match(path)
    index = int(m.group(1)) if m else -1

    fd = None
    for flags in (os.O_RDWR | os.O_NONBLOCK, os.O_RDONLY | os.O_NONBLOCK):
        try:
            fd = os.open(path, flags)
            break
        except OSError:
            continue
    if fd is None:
        return None

    try:
        cap = v4l2_capability()
        fcntl.ioctl(fd, VIDIOC_QUERYCAP, cap)
        effective_caps = (
            cap.device_caps
            if (cap.capabilities & V4L2_CAP_DEVICE_CAPS)
            else cap.capabilities
        )
        return V4L2DeviceInfo(
            path=path,
            index=index,
            card=_decode_cstr(bytes(cap.card)),
            driver=_decode_cstr(bytes(cap.driver)),
            bus_info=_decode_cstr(bytes(cap.bus_info)),
            caps=int(effective_caps),
        )
    except OSError:
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def list_capture_devices() -> List[V4L2DeviceInfo]:
    """List Linux V4L2 capture cameras, excluding idle loopback outputs."""
    devices: List[V4L2DeviceInfo] = []
    for path in list_video_device_paths():
        info = query_device(path)
        if info is None or not info.is_capture:
            continue
        # Idle v4l2loopback devices with exclusive_caps=0 advertise both
        # CAPTURE and OUTPUT; opening them as input blocks forever on read().
        if info.is_loopback and info.is_output:
            continue
        devices.append(info)
    return devices


def list_virtual_camera_devices() -> List[V4L2DeviceInfo]:
    """List Linux V4L2 output devices suitable for virtual camera output."""
    devices: List[V4L2DeviceInfo] = []
    for path in list_video_device_paths():
        info = query_device(path)
        if info is None or not info.is_output:
            continue
        devices.append(info)
    # Prefer v4l2loopback devices first, preserving numeric order within groups.
    devices.sort(key=lambda d: (0 if d.is_loopback else 1, d.index))
    return devices


def _align_dims_for_format(width: int, height: int, fmt: str) -> Tuple[int, int]:
    w = max(2, int(width))
    h = max(2, int(height))
    if fmt in ("YUYV", "UYVY", "YVYU"):
        w = max(2, w & ~1)
    elif fmt == "YU12":
        w = max(2, w & ~1)
        h = max(2, h & ~1)
    return w, h


def _expected_layout(width: int, height: int, fmt: str) -> Tuple[int, int]:
    """Return (bytesperline, sizeimage) for a tightly packed frame."""
    if fmt in ("YUYV", "UYVY", "YVYU"):
        bpl = width * 2
        return bpl, bpl * height
    if fmt == "YU12":
        return width, (width * height * 3) // 2
    if fmt in ("RGB3", "BGR3"):
        bpl = width * 3
        return bpl, bpl * height
    if fmt in ("AB24", "RGB4", "AR24", "XR24", "BGR4"):
        bpl = width * 4
        return bpl, bpl * height
    raise ValueError(f"Unsupported V4L2 pixel format: {fmt!r}")


def _bgr_to_yuyv_numpy(bgr: np.ndarray) -> np.ndarray:
    """Fallback BGR -> YUYV conversion if OpenCV build lacks COLOR_BGR2YUV_YUYV."""
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)
    h, w, _ = yuv.shape
    y = yuv[:, :, 0]
    u = ((yuv[:, 0::2, 1].astype(np.uint16) + yuv[:, 1::2, 1].astype(np.uint16)) >> 1).astype(np.uint8)
    v = ((yuv[:, 0::2, 2].astype(np.uint16) + yuv[:, 1::2, 2].astype(np.uint16)) >> 1).astype(np.uint8)
    out = np.empty((h, w, 2), dtype=np.uint8)
    out[:, 0::2, 0] = y[:, 0::2]
    out[:, 0::2, 1] = u
    out[:, 1::2, 0] = y[:, 1::2]
    out[:, 1::2, 1] = v
    return out


def encode_frame(
    bgr_frame: np.ndarray,
    width: int,
    height: int,
    pixel_format: str,
    bytesperline: int = 0,
) -> np.ndarray:
    """Convert a BGR ndarray to the negotiated V4L2 output buffer."""
    frame = bgr_frame
    if frame.shape[1] != width or frame.shape[0] != height:
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)

    if pixel_format == "YUYV":
        code = getattr(cv2, "COLOR_BGR2YUV_YUYV", None)
        buf = cv2.cvtColor(frame, code) if code is not None else _bgr_to_yuyv_numpy(frame)
    elif pixel_format == "YU12":
        buf = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420)
    elif pixel_format == "RGB3":
        buf = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    elif pixel_format == "BGR3":
        buf = np.ascontiguousarray(frame)
    elif pixel_format in ("AB24", "RGB4"):
        buf = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
    elif pixel_format in ("AR24", "XR24", "BGR4"):
        buf = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
    elif pixel_format == "UYVY":
        buf = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_UYVY)
    elif pixel_format == "YVYU":
        buf = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_YVYU)
    else:
        raise ValueError(f"Unsupported V4L2 pixel format: {pixel_format!r}")

    buf = np.ascontiguousarray(buf)
    if pixel_format != "YU12" and bytesperline > 0:
        row_bytes = buf.nbytes // height
        if bytesperline > row_bytes:
            padded = np.zeros((height, bytesperline), dtype=np.uint8)
            padded[:, :row_bytes] = buf.view(np.uint8).reshape(height, row_bytes)
            buf = padded
    return buf


class V4L2VirtualCamera:
    """Streams BGR frames to a Linux V4L2 output device (e.g. /dev/video1)."""

    def __init__(
        self,
        device_path: str,
        width: int,
        height: int,
        fps: float = 30.0,
        pixel_format: str = "YUYV",
    ):
        self.device_path = device_path
        self.requested_width = int(width)
        self.requested_height = int(height)
        self.fps = max(1.0, float(fps))
        self.requested_pixel_format = pixel_format.upper()

        self.width: int = self.requested_width
        self.height: int = self.requested_height
        self.pixel_format: str = self.requested_pixel_format
        self.bytesperline: int = 0
        self.sizeimage: int = 0
        self.card_name: str = ""
        self._fd: Optional[int] = None

    @property
    def is_open(self) -> bool:
        return self._fd is not None

    def open(self) -> None:
        if not is_supported():
            raise RuntimeError("V4L2 virtual camera output is only supported on Linux.")
        if self._fd is not None:
            return

        try:
            fd = os.open(self.device_path, os.O_RDWR)
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                raise RuntimeError(
                    f"Virtual camera device not found: {self.device_path}"
                ) from exc
            if exc.errno == errno.EACCES:
                raise RuntimeError(
                    f"Permission denied opening {self.device_path} "
                    "(check video group / device ACLs)"
                ) from exc
            if exc.errno == errno.EBUSY:
                raise RuntimeError(
                    f"Virtual camera {self.device_path} is busy (in use by another app)"
                ) from exc
            raise RuntimeError(
                f"Failed to open {self.device_path}: {exc.strerror or exc}"
            ) from exc

        try:
            cap = v4l2_capability()
            fcntl.ioctl(fd, VIDIOC_QUERYCAP, cap)
            effective_caps = (
                cap.device_caps
                if (cap.capabilities & V4L2_CAP_DEVICE_CAPS)
                else cap.capabilities
            )
            self.card_name = _decode_cstr(bytes(cap.card))
            if not (effective_caps & V4L2_CAP_VIDEO_OUTPUT):
                raise RuntimeError(
                    f"{self.device_path} ({self.card_name or 'unknown'}) is not a "
                    "V4L2 video output device (or is already being written to by another app)"
                )

            candidates: List[str] = []
            for fmt_name in (self.requested_pixel_format, *DEFAULT_PIXEL_FORMATS):
                if fmt_name in SUPPORTED_PIXEL_FORMATS and fmt_name not in candidates:
                    candidates.append(fmt_name)

            negotiated = None
            last_err: Optional[OSError] = None
            for fmt_name in candidates:
                req_w, req_h = _align_dims_for_format(
                    self.requested_width, self.requested_height, fmt_name
                )
                bpl, sizeimage = _expected_layout(req_w, req_h, fmt_name)
                vfmt = v4l2_format()
                vfmt.type = V4L2_BUF_TYPE_VIDEO_OUTPUT
                vfmt.fmt.pix.width = req_w
                vfmt.fmt.pix.height = req_h
                vfmt.fmt.pix.pixelformat = fourcc_code(fmt_name)
                vfmt.fmt.pix.field = V4L2_FIELD_NONE
                vfmt.fmt.pix.bytesperline = bpl
                vfmt.fmt.pix.sizeimage = sizeimage
                vfmt.fmt.pix.colorspace = V4L2_COLORSPACE_SRGB
                try:
                    fcntl.ioctl(fd, VIDIOC_S_FMT, vfmt)
                except OSError as exc:
                    last_err = exc
                    continue

                actual_fmt = fourcc_str(vfmt.fmt.pix.pixelformat)
                if actual_fmt not in SUPPORTED_PIXEL_FORMATS:
                    last_err = OSError(
                        errno.EINVAL,
                        f"Device negotiated unsupported pixel format {actual_fmt!r}",
                    )
                    continue
                negotiated = (vfmt, actual_fmt)
                break

            if negotiated is None:
                detail = last_err.strerror if last_err and last_err.strerror else str(last_err)
                raise RuntimeError(
                    f"Failed to configure format on {self.device_path}: {detail}"
                )

            vfmt, actual_fmt = negotiated
            self.width = int(vfmt.fmt.pix.width)
            self.height = int(vfmt.fmt.pix.height)
            self.pixel_format = actual_fmt
            self.bytesperline = int(vfmt.fmt.pix.bytesperline)
            self.sizeimage = int(vfmt.fmt.pix.sizeimage)

            # Best-effort frame-rate advertisement so consumers see the target FPS.
            try:
                parm = v4l2_streamparm()
                parm.type = V4L2_BUF_TYPE_VIDEO_OUTPUT
                parm.parm.output.timeperframe.numerator = 1000
                parm.parm.output.timeperframe.denominator = max(1000, int(round(self.fps * 1000)))
                fcntl.ioctl(fd, VIDIOC_S_PARM, parm)
            except OSError:
                pass

            self._fd = fd
            label = f" ({self.card_name})" if self.card_name else ""
            print(
                f"[V4L2VirtualCamera] Opened {self.device_path}{label} "
                f"at {self.width}x{self.height} {self.pixel_format} @ {self.fps:.1f}fps",
                flush=True,
            )
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

    def write(self, bgr_frame: np.ndarray) -> None:
        if self._fd is None:
            raise RuntimeError("V4L2VirtualCamera is not open")
        buf = encode_frame(
            bgr_frame, self.width, self.height, self.pixel_format, self.bytesperline
        )
        view = memoryview(buf).cast("B")
        total = len(view)
        written = 0
        while written < total:
            n = os.write(self._fd, view[written:])
            if n <= 0:
                raise OSError(errno.EIO, f"Short write to {self.device_path}")
            written += n

    def close(self) -> None:
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            os.close(fd)
        except OSError:
            pass
        print(f"[V4L2VirtualCamera] Closed {self.device_path}", flush=True)

    def __enter__(self) -> "V4L2VirtualCamera":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
