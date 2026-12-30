"""Tests for Linux V4L2 virtual camera discovery, encoding, UI integration, and CLI."""

import ctypes
import errno
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, mock_open, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import modules.core as core  # noqa: E402
import modules.globals as settings  # noqa: E402
import modules.ui as ui  # noqa: E402
from modules import v4l2_output  # noqa: E402

_APP = None


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


def _test_frame(w: int = 32, h: int = 24) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Keep stripe boundaries on even columns so 4:2:2 chroma pairs stay uniform.
    c1 = (w // 3) & ~1
    c2 = (2 * w // 3) & ~1
    img[:, :c1] = (200, 40, 20)
    img[:, c1:c2] = (30, 180, 40)
    img[:, c2:] = (20, 30, 220)
    return img


class V4L2StructAndEncodingTest(unittest.TestCase):
    def test_v4l2_struct_sizes_match_kernel_abi(self):
        self.assertEqual(ctypes.sizeof(v4l2_output.v4l2_capability), 104)
        self.assertEqual(ctypes.sizeof(v4l2_output.v4l2_pix_format), 48)
        self.assertEqual(ctypes.sizeof(v4l2_output.v4l2_streamparm), 204)
        expected_fmt_size = 208 if ctypes.sizeof(ctypes.c_void_p) == 8 else 204
        expected_fmt_offset = 8 if ctypes.sizeof(ctypes.c_void_p) == 8 else 4
        self.assertEqual(ctypes.sizeof(v4l2_output.v4l2_format), expected_fmt_size)
        self.assertEqual(v4l2_output.v4l2_format.fmt.offset, expected_fmt_offset)

    def test_fourcc_roundtrip(self):
        for code in ("YUYV", "YU12", "RGB3", "BGR3", "UYVY"):
            self.assertEqual(v4l2_output.fourcc_str(v4l2_output.fourcc_code(code)), code)

    def test_encode_frame_formats_and_roundtrip(self):
        frame = _test_frame(64, 48)
        yuyv = v4l2_output.encode_frame(frame, 64, 48, "YUYV")
        self.assertEqual(yuyv.nbytes, 64 * 48 * 2)
        rt = cv2.cvtColor(yuyv, cv2.COLOR_YUV2BGR_YUYV)
        self.assertLessEqual(int(np.abs(frame.astype(int) - rt.astype(int)).max()), 3)

        yu12 = v4l2_output.encode_frame(frame, 64, 48, "YU12")
        self.assertEqual(yu12.nbytes, 64 * 48 * 3 // 2)

        rgb3 = v4l2_output.encode_frame(frame, 64, 48, "RGB3")
        self.assertEqual(rgb3.nbytes, 64 * 48 * 3)
        np.testing.assert_array_equal(rgb3[:, :, 0], frame[:, :, 2])

        bgr3 = v4l2_output.encode_frame(frame, 64, 48, "BGR3")
        np.testing.assert_array_equal(bgr3, frame)

        rgb4 = v4l2_output.encode_frame(frame, 64, 48, "RGB4")
        self.assertEqual(rgb4.nbytes, 64 * 48 * 4)

        bgr4 = v4l2_output.encode_frame(frame, 64, 48, "BGR4")
        self.assertEqual(bgr4.nbytes, 64 * 48 * 4)

    def test_encode_frame_resizes_and_pads_bytesperline(self):
        frame = _test_frame(64, 48)
        resized = v4l2_output.encode_frame(frame, 32, 24, "YUYV")
        self.assertEqual(resized.nbytes, 32 * 24 * 2)

        padded = v4l2_output.encode_frame(frame, 32, 24, "BGR3", bytesperline=128)
        self.assertEqual(padded.shape, (24, 128))
        self.assertEqual(padded.nbytes, 24 * 128)

    def test_numpy_yuyv_fallback_matches_opencv(self):
        frame = _test_frame(64, 48)
        fallback = v4l2_output._bgr_to_yuyv_numpy(frame)
        self.assertEqual(fallback.shape, (48, 64, 2))
        self.assertEqual(fallback.nbytes, 64 * 48 * 2)


class V4L2DeviceDiscoveryTest(unittest.TestCase):
    def test_capture_and_virtual_camera_filtering(self):
        # Simulate:
        # /dev/video0: real capture webcam
        # /dev/video1: metadata node (no capture, no output)
        # /dev/video2: idle loopback with exclusive_caps=1 (output only)
        # /dev/video10: idle loopback with exclusive_caps=0 (both capture and output)
        # /dev/video20: active loopback fed by DroidCam (capture only)
        fake_infos = {
            "/dev/video0": v4l2_output.V4L2DeviceInfo(
                "/dev/video0", 0, "USB Webcam", "uvcvideo", "usb-0", v4l2_output.V4L2_CAP_VIDEO_CAPTURE
            ),
            "/dev/video1": v4l2_output.V4L2DeviceInfo(
                "/dev/video1", 1, "USB Webcam", "uvcvideo", "usb-0", 0x00800000
            ),
            "/dev/video2": v4l2_output.V4L2DeviceInfo(
                "/dev/video2", 2, "OBS Virtual Camera", "v4l2 loopback", "platform:v4l2loopback-000",
                v4l2_output.V4L2_CAP_VIDEO_OUTPUT,
            ),
            "/dev/video10": v4l2_output.V4L2DeviceInfo(
                "/dev/video10", 10, "Deep-Live-Cam", "v4l2 loopback", "platform:v4l2loopback-001",
                v4l2_output.V4L2_CAP_VIDEO_CAPTURE | v4l2_output.V4L2_CAP_VIDEO_OUTPUT,
            ),
            "/dev/video20": v4l2_output.V4L2DeviceInfo(
                "/dev/video20", 20, "DroidCam", "v4l2 loopback", "platform:v4l2loopback-002",
                v4l2_output.V4L2_CAP_VIDEO_CAPTURE,
            ),
        }
        paths = list(fake_infos.keys())
        with patch.object(v4l2_output, "list_video_device_paths", return_value=paths), \
             patch.object(v4l2_output, "query_device", side_effect=lambda p: fake_infos[p]):
            captures = v4l2_output.list_capture_devices()
            virtuals = v4l2_output.list_virtual_camera_devices()

        self.assertEqual([d.path for d in captures], ["/dev/video0", "/dev/video20"])
        self.assertEqual([d.path for d in virtuals], ["/dev/video2", "/dev/video10"])


class V4L2VirtualCameraWriterTest(unittest.TestCase):
    def test_open_negotiates_fallback_format_and_writes_all_bytes(self):
        written_chunks = []
        s_fmt_attempts = []

        def fake_ioctl(fd, req, arg):
            if req == v4l2_output.VIDIOC_QUERYCAP:
                arg.card = b"Fake Loopback"
                arg.driver = b"v4l2 loopback"
                arg.capabilities = v4l2_output.V4L2_CAP_DEVICE_CAPS | v4l2_output.V4L2_CAP_VIDEO_OUTPUT
                arg.device_caps = v4l2_output.V4L2_CAP_VIDEO_OUTPUT
                return 0
            if req == v4l2_output.VIDIOC_S_FMT:
                code = v4l2_output.fourcc_str(arg.fmt.pix.pixelformat)
                s_fmt_attempts.append(code)
                if code == "YUYV":
                    raise OSError(errno.EINVAL, "YUYV rejected")
                # Kernel locks to 32x24 YU12
                arg.fmt.pix.width = 32
                arg.fmt.pix.height = 24
                arg.fmt.pix.pixelformat = v4l2_output.fourcc_code("YU12")
                arg.fmt.pix.bytesperline = 32
                arg.fmt.pix.sizeimage = 32 * 24 * 3 // 2
                return 0
            if req == v4l2_output.VIDIOC_S_PARM:
                return 0
            raise AssertionError(f"Unexpected ioctl {req:#x}")

        def fake_write(fd, data):
            # Simulate a partial write followed by the remainder.
            chunk = bytes(data[:100])
            written_chunks.append(chunk)
            return len(chunk)

        closed_fds = []
        with patch.object(v4l2_output, "is_supported", return_value=True), \
             patch("os.open", return_value=42), \
             patch("os.close", side_effect=lambda fd: closed_fds.append(fd)), \
             patch("os.write", side_effect=fake_write), \
             patch.object(v4l2_output.fcntl, "ioctl", side_effect=fake_ioctl):
            cam = v4l2_output.V4L2VirtualCamera("/dev/video9", 64, 48, 30.0)
            cam.open()
            self.assertEqual(s_fmt_attempts, ["YUYV", "YU12"])
            self.assertEqual((cam.width, cam.height, cam.pixel_format), (32, 24, "YU12"))
            cam.write(_test_frame(64, 48))
            cam.close()

        self.assertEqual(sum(len(c) for c in written_chunks), 32 * 24 * 3 // 2)
        self.assertEqual(closed_fds, [42])

    def test_open_rejects_non_output_device_and_closes_fd(self):
        closed_fds = []

        def fake_ioctl(fd, req, arg):
            if req == v4l2_output.VIDIOC_QUERYCAP:
                arg.card = b"Real Webcam"
                arg.capabilities = v4l2_output.V4L2_CAP_VIDEO_CAPTURE
                return 0
            return 0

        with patch.object(v4l2_output, "is_supported", return_value=True), \
             patch("os.open", return_value=77), \
             patch("os.close", side_effect=lambda fd: closed_fds.append(fd)), \
             patch.object(v4l2_output.fcntl, "ioctl", side_effect=fake_ioctl):
            cam = v4l2_output.V4L2VirtualCamera("/dev/video0", 640, 480)
            with self.assertRaisesRegex(RuntimeError, "not a V4L2 video output device"):
                cam.open()

        self.assertEqual(closed_fds, [77])
        self.assertFalse(cam.is_open)


class _StubCapture:
    read_delay = 0.01

    def __init__(self, device_index=0):
        self.device_index = device_index
        self.actual_width = 32
        self.actual_height = 24
        self.actual_fps = 30.0
        self.released = False

    def start(self, width=0, height=0, fps=0):
        return True

    def read(self):
        time.sleep(self.read_delay)
        return True, _test_frame(32, 24)

    def release(self):
        self.released = True


class _StubVirtualCamera:
    instances = []

    def __init__(self, device_path, width, height, fps=30.0, pixel_format="YUYV"):
        self.device_path = device_path
        self.width = width
        self.height = height
        self.fps = fps
        self.pixel_format = pixel_format
        self.card_name = "Stub Virtual Cam"
        self.opened = False
        self.closed = False
        self.frames = []
        self.fail_on_write = False
        self.__class__.instances.append(self)

    def open(self):
        self.opened = True

    def write(self, frame):
        if self.fail_on_write:
            raise OSError(errno.ENODEV, "Device removed")
        self.frames.append(frame.copy())

    def close(self):
        self.closed = True


class VirtualCameraSessionAndUITest(unittest.TestCase):
    def setUp(self):
        _StubVirtualCamera.instances.clear()
        self.addCleanup(ui._stop_live_session)

    def test_windowless_session_streams_and_stops_cleanly(self):
        with patch.multiple(settings, source_path=None, map_faces=False, live_show_preview=False), \
             patch.object(ui, "VideoCapturer", _StubCapture), \
             patch.object(ui, "V4L2VirtualCamera", _StubVirtualCamera), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "detect_many_faces_fast", lambda *_: None), \
             patch.object(ui, "update_status", lambda *_: None):
            session = ui.VirtualCameraSession(0, "/dev/video1")
            self.assertTrue(session.started)
            self.assertIsNone(ui._WEBCAM_PREVIEW)

            deadline = time.time() + 3.0
            while len(session._vcam.frames) < 3 and time.time() < deadline:
                time.sleep(0.02)
            self.assertGreaterEqual(len(session._vcam.frames), 3)

            cap = session._cap
            vcam = session._vcam
            session.stop()
            self.assertTrue(session._capture_worker.isFinished())
            self.assertTrue(session._processing_worker.isFinished())
            self.assertTrue(vcam.closed)
            self.assertTrue(cap.released)

    def test_windowless_session_stops_cleanly_on_vcam_write_error(self):
        class _FailingVcam(_StubVirtualCamera):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fail_on_write = True

        stopped_events = []
        with patch.multiple(settings, source_path=None, map_faces=False, live_show_preview=False), \
             patch.object(ui, "VideoCapturer", _StubCapture), \
             patch.object(ui, "V4L2VirtualCamera", _FailingVcam), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "detect_many_faces_fast", lambda *_: None), \
             patch.object(ui, "update_status", lambda *_: None):
            session = ui.VirtualCameraSession(0, "/dev/video1")
            session.stopped.connect(lambda: stopped_events.append(True))
            self.assertTrue(session.started)

            deadline = time.time() + 3.0
            while not stopped_events and time.time() < deadline:
                _APP.processEvents()
                time.sleep(0.01)

            self.assertTrue(stopped_events, "Session did not stop after vcam write error")
            self.assertTrue(session._capture_worker.isFinished())
            self.assertTrue(session._processing_worker.isFinished())
            self.assertTrue(_StubVirtualCamera.instances[-1].closed)

    def test_same_input_and_output_device_is_rejected(self):
        messages = []
        with patch.object(ui, "update_status", side_effect=messages.append):
            cap, vcam = ui._open_capture_and_vcam(1, "/dev/video1")
        self.assertIsNone(cap)
        self.assertIsNone(vcam)
        self.assertTrue(any("cannot be the same device" in m for m in messages))

    def test_preview_window_can_also_stream_to_v4l2(self):
        with patch.multiple(settings, source_path=None, map_faces=False), \
             patch.object(ui, "VideoCapturer", _StubCapture), \
             patch.object(ui, "V4L2VirtualCamera", _StubVirtualCamera), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "detect_many_faces_fast", lambda *_: None), \
             patch.object(ui, "update_status", lambda *_: None):
            window = ui.WebcamPreviewWindow(0, v4l2_device="/dev/video1")
            self.addCleanup(window.deleteLater)
            vcam = window._vcam
            self.assertIsNotNone(vcam)
            deadline = time.time() + 3.0
            while len(vcam.frames) < 2 and time.time() < deadline:
                time.sleep(0.02)
            self.assertGreaterEqual(len(vcam.frames), 2)
            window.close()
            self.assertTrue(vcam.closed)
            self.assertTrue(window._cap.released)

    def test_main_window_v4l2_output_replaces_preview_window_and_toggles_stop_live(self):
        fake_vcam_info = v4l2_output.V4L2DeviceInfo(
            "/dev/video1", 1, "OBS Virtual Camera", "v4l2 loopback", "platform:v4l2loopback-000",
            v4l2_output.V4L2_CAP_VIDEO_OUTPUT,
        )
        with patch.multiple(
            settings,
            source_path="fake.jpg",
            map_faces=False,
            live_v4l2_device=None,
            live_show_preview=False,
        ), patch.object(ui, "load_switch_states"), \
             patch.object(ui, "save_switch_states") as save_mock, \
             patch.object(ui, "get_available_cameras", return_value=([0], ["Webcam (/dev/video0)"])), \
             patch.object(ui, "get_available_virtual_cameras", return_value=[fake_vcam_info]), \
             patch.object(ui.v4l2_output, "is_supported", return_value=True), \
             patch.object(ui, "VideoCapturer", _StubCapture), \
             patch.object(ui, "V4L2VirtualCamera", _StubVirtualCamera), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "detect_many_faces_fast", lambda *_: None), \
             patch.object(ui, "imread_unicode", lambda *_: None), \
             patch.object(ui, "update_status", lambda *_: None), \
             patch("modules.face_analyser.get_face_analyser", lambda: None), \
             patch("modules.processors.frame.face_swapper.get_face_swapper", lambda: None):
            window = ui.MainWindow(lambda: None, lambda: None)
            self.addCleanup(window.deleteLater)
            # Refresh/init must not spuriously persist switch states.
            save_mock.assert_not_called()
            self.assertEqual(window.cb_live_output.count(), 2)
            self.assertIsNone(window._selected_v4l2_device())
            self.assertFalse(window.sw_live_preview.isEnabled())

            # Select the V4L2 virtual camera (default: no preview window).
            window.cb_live_output.setCurrentIndex(1)
            self.assertEqual(window._selected_v4l2_device(), "/dev/video1")
            self.assertEqual(settings.live_v4l2_device, "/dev/video1")
            self.assertTrue(window.sw_live_preview.isEnabled())
            self.assertFalse(window.sw_live_preview.isChecked())

            # Start Live -> headless VirtualCameraSession, NO WebcamPreviewWindow.
            window.btn_live.click()
            self.assertIsNotNone(ui._VIRTUAL_CAM_SESSION)
            self.assertIsNone(ui._WEBCAM_PREVIEW)
            self.assertEqual(window.btn_live.text(), "Stop Live")
            self.assertFalse(window.cb_live_output.isEnabled())

            # Click again -> stops cleanly and restores UI state.
            window.btn_live.click()
            self.assertIsNone(ui._VIRTUAL_CAM_SESSION)
            self.assertEqual(window.btn_live.text(), "Live")
            self.assertTrue(window.cb_live_output.isEnabled())

    def test_switch_states_persistence_respects_cli_override(self):
        with patch.dict(vars(settings)):
            settings.live_v4l2_device = None
            settings.live_show_preview = False
            with patch(
                "builtins.open",
                mock_open(read_data='{"live_v4l2_device": "/dev/video5", "live_show_preview": true}'),
            ):
                ui.load_switch_states()
            self.assertEqual(settings.live_v4l2_device, "/dev/video5")
            self.assertTrue(settings.live_show_preview)

            # CLI override already set before load_switch_states() must win.
            settings.live_v4l2_device = "/dev/video9"
            with patch(
                "builtins.open",
                mock_open(read_data='{"live_v4l2_device": "/dev/video5"}'),
            ):
                ui.load_switch_states()
            self.assertEqual(settings.live_v4l2_device, "/dev/video9")


class VirtualCameraSubprocessShutdownTest(unittest.TestCase):
    CHILD = r"""
import os, sys, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, {root!r})
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
import modules.globals, modules.ui as ui

class SlowCap:
    def __init__(self, i=0):
        self.actual_width = 16; self.actual_height = 16; self.actual_fps = 30.0
    def start(self, *a, **k): return True
    def read(self):
        time.sleep(0.3)
        return True, np.zeros((16, 16, 3), dtype=np.uint8)
    def release(self): pass

class FakeVcam:
    def __init__(self, dev, w, h, fps=30.0):
        self.device_path = dev; self.width = w; self.height = h; self.pixel_format = "YUYV"; self.card_name = "Fake"
    def open(self): pass
    def write(self, frame): pass
    def close(self): pass

ui.VideoCapturer = SlowCap
ui.V4L2VirtualCamera = FakeVcam
ui.get_frame_processors_modules = lambda *_: []
ui.detect_one_face_fast = lambda *_: None
ui.detect_many_faces_fast = lambda *_: None
ui.WORKER_SHUTDOWN_GRACE_MS = 50
modules.globals.source_path = None
modules.globals.map_faces = False

app = QApplication([])
session = ui.VirtualCameraSession(0, "/dev/video1")
assert session.started
def finish():
    session.stop()
    app.quit()
QTimer.singleShot(250, finish)
app.exec()
"""

    def test_virtual_camera_session_exits_cleanly(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
            handle.write(self.CHILD.format(root=root))
            child = handle.name
        self.addCleanup(lambda: os.path.exists(child) and os.remove(child))

        result = subprocess.run(
            [sys.executable, child], capture_output=True, text=True, timeout=60
        )
        output = result.stdout + result.stderr
        self.assertNotIn("QThread: Destroyed", output, output[-2000:])
        self.assertEqual(result.returncode, 0, output[-2000:])


class HeadlessV4L2CLITest(unittest.TestCase):
    def test_parse_args_v4l2_options(self):
        argv = [
            "run.py",
            "-s", "face.jpg",
            "--v4l2-output", "/dev/video1",
            "--camera", "0",
            "--capture-resolution", "1280x720",
        ]
        with patch.dict(vars(settings)), \
             patch.object(sys, "argv", argv), \
             patch.object(core, "suggest_execution_providers", return_value=["cpu"]), \
             patch.object(core, "suggest_default_execution_provider", return_value="cpu"), \
             patch.object(core, "decode_execution_providers", return_value=["CPUExecutionProvider"]):
            core.parse_args()
            self.assertEqual(settings.source_path, "face.jpg")
            self.assertEqual(settings.live_v4l2_device, "/dev/video1")
            self.assertEqual(settings.live_camera_index, 0)
            self.assertEqual(settings.capture_resolution, (1280, 720))
            self.assertTrue(settings.headless)
            self.assertIsNone(settings.target_path)
            self.assertIsNone(settings.output_path)

    def test_run_routes_source_plus_v4l2_to_start_live_v4l2(self):
        with patch.dict(vars(settings)), \
             patch.object(core, "parse_args"), \
             patch.object(core, "pre_check", return_value=True), \
             patch.object(core, "get_frame_processors_modules", return_value=[]), \
             patch.object(core, "limit_resources"), \
             patch.object(core, "start") as mock_start, \
             patch.object(core, "start_live_v4l2") as mock_live:
            settings.headless = True
            settings.live_v4l2_device = "/dev/video1"
            settings.target_path = None
            settings.output_path = None
            core.run()
        mock_live.assert_called_once()
        mock_start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
