from __future__ import annotations

import contextlib
import importlib
import io
import sys
import types
import unittest
from unittest import mock


def _reload_platform_info(providers: list[str]):
    fake_ort = types.SimpleNamespace(get_available_providers=lambda: list(providers))
    with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}, clear=False):
        sys.modules.pop("modules.platform_info", None)
        mod = importlib.import_module("modules.platform_info")
    sys.modules.pop("modules.platform_info", None)
    return mod


@contextlib.contextmanager
def _load_core_with_providers(providers: list[str], *, torch_available: bool = False):
    empty_cache_calls: list[bool] = []
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: torch_available,
            empty_cache=lambda: empty_cache_calls.append(True),
        ),
        version=types.SimpleNamespace(hip="7.0" if torch_available else None),
    )
    fake_ort = types.SimpleNamespace(get_available_providers=lambda: list(providers))
    stubs = {
        "cv2": types.SimpleNamespace(
            IMREAD_COLOR=1,
            imdecode=lambda *_a, **_k: None,
            imencode=lambda *_a, **_k: (True, types.SimpleNamespace(tofile=lambda *_x, **_y: None)),
        ),
        "numpy": types.SimpleNamespace(uint8=int, fromfile=lambda *_a, **_k: b""),
        "torch": fake_torch,
        "onnxruntime": fake_ort,
        "tensorflow": types.SimpleNamespace(),
        "modules.metadata": types.SimpleNamespace(name="Deep-Live-Cam", version="test"),
        "modules.ui": types.SimpleNamespace(
            check_and_ignore_nsfw=lambda *_a, **_k: False,
            update_status=lambda *_a, **_k: None,
            init=lambda *_a, **_k: types.SimpleNamespace(mainloop=lambda: None),
        ),
        "modules.processors.frame.core": types.SimpleNamespace(
            get_frame_processors_modules=lambda _names: [],
            process_video_in_memory=lambda *_a, **_k: True,
        ),
        "modules.utilities": types.SimpleNamespace(
            has_image_extension=lambda _p: False,
            is_image=lambda _p: False,
            is_video=lambda _p: False,
            detect_fps=lambda _p: 30.0,
            get_processing_fps_ratio=lambda _p: "30/1",
            create_video=lambda *_a, **_k: True,
            extract_frames=lambda *_a, **_k: None,
            get_temp_frame_paths=lambda _p: [],
            finalize_output=lambda *_a, **_k: True,
            create_temp=lambda _p: None,
            clean_temp=lambda _p: None,
            normalize_output_path=lambda _s, _t, o: o,
        ),
    }
    with mock.patch.dict(sys.modules, stubs, clear=False):
        sys.modules.pop("modules.platform_info", None)
        sys.modules.pop("modules.core", None)
        core = importlib.import_module("modules.core")
        saved_globals = dict(vars(core.modules.globals))
        try:
            yield core, empty_cache_calls
        finally:
            core.modules.globals.__dict__.clear()
            core.modules.globals.__dict__.update(saved_globals)
            sys.modules.pop("modules.core", None)
            sys.modules.pop("modules.platform_info", None)


class PlatformInfoRocmTests(unittest.TestCase):
    def test_rocm_provider_detection_and_label(self) -> None:
        pi = _reload_platform_info(["ROCMExecutionProvider", "CPUExecutionProvider"])
        self.assertTrue(pi.HAS_ROCM_PROVIDER)
        self.assertFalse(pi.HAS_MIGRAPHX_PROVIDER)
        self.assertTrue(pi.HAS_AMD_ROCM_PROVIDER)
        self.assertEqual(pi.accelerator_label(), "ROCm (AMD)")

    def test_migraphx_provider_detection_and_label(self) -> None:
        pi = _reload_platform_info(["MIGraphXExecutionProvider", "CPUExecutionProvider"])
        self.assertFalse(pi.HAS_ROCM_PROVIDER)
        self.assertTrue(pi.HAS_MIGRAPHX_PROVIDER)
        self.assertTrue(pi.HAS_AMD_ROCM_PROVIDER)
        self.assertEqual(pi.accelerator_label(), "MIGraphX (AMD ROCm)")

    def test_detects_onnxruntime_gpu_and_rocm_conflict(self) -> None:
        pi = _reload_platform_info(["CUDAExecutionProvider", "CPUExecutionProvider"])
        with mock.patch.object(
            pi,
            "installed_onnxruntime_packages",
            return_value=["onnxruntime-gpu==1.30.0", "onnxruntime-rocm==1.22.2.post3"],
        ):
            conflict = pi.detect_provider_conflict()
        self.assertIsNotNone(conflict)
        self.assertIn("onnxruntime-gpu", conflict)
        self.assertIn("requirements-rocm.txt", conflict)

    def test_no_conflict_when_only_rocm_installed(self) -> None:
        pi = _reload_platform_info(["ROCMExecutionProvider", "CPUExecutionProvider"])
        with mock.patch.object(
            pi,
            "installed_onnxruntime_packages",
            return_value=["onnxruntime-rocm==1.22.2.post3"],
        ):
            self.assertIsNone(pi.detect_provider_conflict())


class CoreRocmProviderTests(unittest.TestCase):
    def test_rocm_provider_is_default_and_decoded(self) -> None:
        with _load_core_with_providers(["ROCMExecutionProvider", "CPUExecutionProvider"]) as (core, _):
            self.assertEqual(core.suggest_default_execution_provider(), "rocm")
            self.assertIn("rocm", core.suggest_execution_providers())
            self.assertEqual(core.decode_execution_providers(["rocm"]), ["ROCMExecutionProvider"])

            with mock.patch.object(sys, "argv", ["run.py", "--execution-provider", "rocm"]):
                core.parse_args()
            self.assertEqual(core.modules.globals.execution_providers, ["ROCMExecutionProvider"])
            self.assertEqual(core.modules.globals.execution_threads, 1)

    def test_migraphx_exposes_rocm_alias_and_default(self) -> None:
        with _load_core_with_providers(["MIGraphXExecutionProvider", "CPUExecutionProvider"]) as (core, _):
            self.assertEqual(core.suggest_default_execution_provider(), "migraphx")
            choices = core.suggest_execution_providers()
            self.assertIn("migraphx", choices)
            self.assertIn("rocm", choices)
            self.assertEqual(
                core.decode_execution_providers(["rocm"]),
                ["MIGraphXExecutionProvider"],
            )
            self.assertEqual(
                core.decode_execution_providers(["migraphx"]),
                ["MIGraphXExecutionProvider"],
            )

            with mock.patch.object(sys, "argv", ["run.py", "--execution-provider", "rocm"]):
                core.parse_args()
            self.assertEqual(core.modules.globals.execution_providers, ["MIGraphXExecutionProvider"])
            self.assertEqual(core.modules.globals.execution_threads, 1)

    def test_invalid_rocm_provider_includes_actionable_hint(self) -> None:
        with _load_core_with_providers(["CUDAExecutionProvider", "CPUExecutionProvider"]) as (core, _):
            stderr = io.StringIO()
            with mock.patch.object(
                core.modules.platform_info,
                "detect_provider_conflict",
                return_value=None,
            ), mock.patch.object(sys, "argv", ["run.py", "--execution-provider", "rocm"]), \
                    contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as ctx:
                    core.parse_args()
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("invalid choice: 'rocm'", stderr.getvalue())
            self.assertIn("requirements-rocm.txt", stderr.getvalue())

    def test_release_resources_clears_cache_for_rocm_when_torch_available(self) -> None:
        with _load_core_with_providers(
            ["ROCMExecutionProvider", "CPUExecutionProvider"],
            torch_available=True,
        ) as (core, cache_calls):
            core.modules.globals.execution_providers = ["ROCMExecutionProvider"]
            core.release_resources()
            self.assertEqual(len(cache_calls), 1)


class OnnxEnhancerRocmTests(unittest.TestCase):
    def test_build_provider_config_keeps_rocm_and_migraphx_bare(self) -> None:
        from modules.processors.frame import _onnx_enhancer

        cfg = _onnx_enhancer.build_provider_config(
            ["ROCMExecutionProvider", "MIGraphXExecutionProvider", "CPUExecutionProvider"]
        )
        self.assertEqual(
            cfg,
            ["ROCMExecutionProvider", "MIGraphXExecutionProvider", "CPUExecutionProvider"],
        )

    def test_run_inference_uses_iobinding_for_rocm_and_falls_back(self) -> None:
        import numpy as np
        from modules.processors.frame import _onnx_enhancer

        expected = np.ones((1, 3, 4, 4), dtype=np.float32)

        class FakeIOBinding:
            def __init__(self) -> None:
                self.bound_inputs: list[tuple[str, object]] = []
                self.bound_outputs: list[tuple[str, str, int]] = []

            def bind_ortvalue_input(self, name, val) -> None:
                self.bound_inputs.append((name, val))

            def bind_output(self, name, device, device_id) -> None:
                self.bound_outputs.append((name, device, device_id))

            def get_outputs(self):
                return [types.SimpleNamespace(numpy=lambda: expected)]

        io_binding = FakeIOBinding()
        session = types.SimpleNamespace(
            get_providers=lambda: ["ROCMExecutionProvider", "CPUExecutionProvider"],
            io_binding=lambda: io_binding,
            get_outputs=lambda: [types.SimpleNamespace(name="out")],
            run_with_iobinding=lambda _io: None,
            run=lambda *_a, **_k: [expected * 2],
        )

        with mock.patch.object(
            _onnx_enhancer.onnxruntime.OrtValue,
            "ortvalue_from_numpy",
            return_value="ort-val",
        ) as ort_from_np:
            out = _onnx_enhancer.run_inference(session, "in", expected)

        ort_from_np.assert_called_once_with(expected, "cuda", 0)
        self.assertEqual(io_binding.bound_outputs, [("out", "cuda", 0)])
        self.assertTrue(np.array_equal(out, expected))

        # Verify fallback to session.run when IO binding fails
        with mock.patch.object(
            _onnx_enhancer.onnxruntime.OrtValue,
            "ortvalue_from_numpy",
            side_effect=RuntimeError("binding unsupported"),
        ):
            fallback = _onnx_enhancer.run_inference(session, "in", expected)
        self.assertTrue(np.array_equal(fallback, expected * 2))


class UtilitiesVaapiTests(unittest.TestCase):
    def test_create_video_uses_vaapi_for_rocm_and_falls_back_on_failure(self) -> None:
        from tests.test_utilities import _load_utilities_module

        utilities = _load_utilities_module()
        fake_modules = types.SimpleNamespace(
            globals=types.SimpleNamespace(
                execution_providers=["ROCMExecutionProvider"],
                video_encoder="libx264",
                video_quality=20,
            )
        )

        calls: list[list[str]] = []

        def fake_run_ffmpeg(args):
            calls.append(args)
            return len(calls) > 1  # fail VAAPI, succeed on software fallback

        with mock.patch.object(utilities, "modules", fake_modules), \
                mock.patch.object(utilities, "_find_vaapi_device", return_value="/dev/dri/renderD128"), \
                mock.patch.object(utilities, "get_temp_output_path", return_value="temp.mp4"), \
                mock.patch.object(utilities, "get_temp_directory_path", return_value="tmp"), \
                mock.patch.object(utilities, "run_ffmpeg", side_effect=fake_run_ffmpeg), \
                mock.patch.object(utilities.os.path, "isfile", return_value=True):
            ok = utilities.create_video("target.mp4", 30.0)

        self.assertTrue(ok)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0:2], ["-vaapi_device", "/dev/dri/renderD128"])
        self.assertEqual(calls[0][calls[0].index("-c:v") + 1], "h264_vaapi")
        self.assertIn("format=nv12,hwupload", calls[0][calls[0].index("-vf") + 1])
        self.assertNotIn("-pix_fmt", calls[0])
        self.assertEqual(calls[1][calls[1].index("-c:v") + 1], "libx264")

    def test_create_video_uses_software_when_no_vaapi_device(self) -> None:
        from tests.test_utilities import _load_utilities_module

        utilities = _load_utilities_module()
        fake_modules = types.SimpleNamespace(
            globals=types.SimpleNamespace(
                execution_providers=["MIGraphXExecutionProvider"],
                video_encoder="libx265",
                video_quality=22,
            )
        )

        calls: list[list[str]] = []

        with mock.patch.object(utilities, "modules", fake_modules), \
                mock.patch.object(utilities, "_find_vaapi_device", return_value=None), \
                mock.patch.object(utilities, "get_temp_output_path", return_value="temp.mp4"), \
                mock.patch.object(utilities, "get_temp_directory_path", return_value="tmp"), \
                mock.patch.object(utilities, "run_ffmpeg", side_effect=lambda args: calls.append(args) or True), \
                mock.patch.object(utilities.os.path, "isfile", return_value=True):
            ok = utilities.create_video("target.mp4", 30.0)

        self.assertTrue(ok)
        self.assertEqual(len(calls), 1)
        self.assertNotIn("-vaapi_device", calls[0])
        self.assertEqual(calls[0][calls[0].index("-c:v") + 1], "libx265")
        self.assertIn("-pix_fmt", calls[0])


class OnnxOptimizeRocmTests(unittest.TestCase):
    def test_rewrites_4d_reduce_mean_to_global_average_pool(self) -> None:
        import os
        import tempfile
        import numpy as np
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper, numpy_helper
        from modules.onnx_optimize import optimize_for_rocm

        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = os.path.join(tmpdir, "swap_like.onnx")
            x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8, 4, 4])
            y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8, 1, 1])
            emap = numpy_helper.from_array(np.eye(512, dtype=np.float32), name="emap")
            node = helper.make_node("ReduceMean", ["X"], ["Y"], axes=[2, 3], keepdims=1, name="rm0")
            graph = helper.make_graph([node], "g", [x_info], [y_info], initializer=[emap])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
            onnx.save(model, src_path)

            opt_path = optimize_for_rocm(src_path)
            self.assertTrue(opt_path.endswith("_rocm.onnx"))
            opt_model = onnx.load(opt_path)
            self.assertEqual([n.op_type for n in opt_model.graph.node], ["GlobalAveragePool"])
            self.assertEqual(opt_model.graph.initializer[-1].name, "emap")

            # Verify numerical equivalence on CPU
            x = np.random.default_rng(0).standard_normal((1, 8, 4, 4)).astype(np.float32)
            orig_out = ort.InferenceSession(src_path, providers=["CPUExecutionProvider"]).run(None, {"X": x})[0]
            opt_out = ort.InferenceSession(opt_path, providers=["CPUExecutionProvider"]).run(None, {"X": x})[0]
            self.assertTrue(np.allclose(orig_out, opt_out, atol=1e-6))

            # Second call hits on-disk cache
            self.assertEqual(optimize_for_rocm(src_path), opt_path)

    def test_rewrites_trailing_reduce_sum_to_matmul_and_preserves_values(self) -> None:
        import os
        import tempfile
        import numpy as np
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper
        from modules.onnx_optimize import optimize_for_rocm

        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = os.path.join(tmpdir, "gfpgan_like.onnx")
            x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 6, 3, 3])
            y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
            node = helper.make_node("ReduceSum", ["X"], ["Y"], axes=[2, 3, 4], keepdims=0, name="rs0")
            graph = helper.make_graph([node], "g", [x_info], [y_info])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=9)
            onnx.save(model, src_path)

            opt_path = optimize_for_rocm(src_path)
            self.assertTrue(opt_path.endswith("_rocm.onnx"))
            opt_model = onnx.load(opt_path)
            self.assertEqual([n.op_type for n in opt_model.graph.node], ["Reshape", "MatMul", "Reshape"])

            x = np.random.default_rng(1).standard_normal((1, 4, 6, 3, 3)).astype(np.float32)
            orig_out = ort.InferenceSession(src_path, providers=["CPUExecutionProvider"]).run(None, {"X": x})[0]
            opt_out = ort.InferenceSession(opt_path, providers=["CPUExecutionProvider"]).run(None, {"X": x})[0]
            self.assertTrue(np.allclose(orig_out, opt_out, atol=1e-5))


class LinuxV4L2CaptureTests(unittest.TestCase):
    def test_linux_video_capturer_opens_with_cap_v4l2(self) -> None:
        import cv2
        from modules.video_capture import VideoCapturer

        fake_cap = mock.Mock()
        fake_cap.isOpened.return_value = True
        fake_cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_WIDTH: 1920,
            cv2.CAP_PROP_FRAME_HEIGHT: 1080,
            cv2.CAP_PROP_FPS: 30,
        }.get(prop, 0)

        with mock.patch("modules.video_capture.platform.system", return_value="Linux"), \
                mock.patch.object(cv2, "VideoCapture", return_value=fake_cap) as vc, \
                mock.patch.object(VideoCapturer, "_measure_fps", return_value=30.0):
            cap = VideoCapturer(0)
            self.assertTrue(cap.start(1920, 1080, 60))
            self.assertEqual(cap.actual_width, 1920)
            self.assertEqual(cap.actual_height, 1080)
            vc.assert_called_once_with("/dev/video0", cv2.CAP_V4L2)
            cap.release()
            fake_cap.release.assert_called_once()


class RobustFaceDetectionTests(unittest.TestCase):
    def test_padded_fallback_translates_coords_and_restores_threshold(self) -> None:
        import numpy as np
        from modules import face_analyser

        frame = np.zeros((100, 80, 3), dtype=np.uint8)
        calls = []

        class FakeDetModel:
            det_thresh = 0.5

            def detect(self, img, input_size=None, max_num=0, metric="default"):
                calls.append((img.shape[:2], input_size, self.det_thresh))
                # Fail unpadded initial call, succeed on 35% padded call
                if img.shape[0] == 100 and img.shape[1] == 80:
                    return np.empty((0, 5), dtype=np.float32), np.empty((0, 5, 2), dtype=np.float32)
                pad_y = (img.shape[0] - 100) // 2
                pad_x = (img.shape[1] - 80) // 2
                bb = np.array([[pad_x + 10, pad_y + 12, pad_x + 70, pad_y + 88, 0.85]], dtype=np.float32)
                kp = np.array([[[pad_x + 30, pad_y + 40]] * 5], dtype=np.float32)
                return bb, kp

        det = FakeDetModel()
        fa = types.SimpleNamespace(det_model=det)
        bb, kp = face_analyser._detect_with_fallback(fa, frame)

        self.assertEqual(det.det_thresh, 0.5)
        self.assertEqual(len(calls), 2)
        self.assertEqual(bb.shape, (1, 5))
        np.testing.assert_allclose(bb[0, :4], [10, 12, 70, 88])
        np.testing.assert_allclose(kp[0, 0], [30, 40])


if __name__ == "__main__":
    unittest.main()
