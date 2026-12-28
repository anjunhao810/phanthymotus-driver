import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from camera import SharedStreams
from canvas_lifecycle import CanvasCard
from common.vendor_runtime import DriverBundle
from device import WorkerError, build_plugins
from vision_capture import CAMERAS, VisionCapture


class Worker:
    def __init__(self):
        self.calls = []
        self.reading = threading.Event()
        self.age = 0
        self.failure = None

    def call(self, method, **params):
        self.calls.append((method, params))
        if method == 'camera.start':
            return {'streams': ['color']}
        if method == 'camera.stop_streams':
            return {'accepted': True}
        if method != 'camera.capture_frame':
            raise AssertionError(method)
        self.reading.set()
        if self.failure:
            raise WorkerError(self.failure)
        return {'width': 640, 'height': 360, 'encoding': 'rgb8', 'step': 1920,
                'data_bytes': b'\xff\x00\x00' * (640 * 360),
                'transport': {'receive_age_s': self.age}}


class PhotoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.worker = Worker()
        self.shared = SharedStreams(self.worker)
        self.card = VisionCapture(self.shared, self.root)
        self.bundle = DriverBundle([CanvasCard(self.card)])
        self.call('start')

    def call(self, action='capture_photo', **args):
        return self.bundle.dispatch('vision_capture', dict(action=action, **args))

    def test_on_demand_and_original_dimensions(self):
        self.assertEqual([], self.worker.calls)
        for camera, device in CAMERAS.items():
            result = self.call(camera=camera, image_name=camera)
            self.assertTrue(result['ok'], result)
            self.assertEqual(self.worker.calls[-3][1]['camera_id'], device)
            self.assertTrue(result['channel_reply_path'].endswith('/cruzr_y1/photos/'+camera+'.jpg'))
            with Image.open(result['file_path']) as image:
                self.assertEqual((image.format, image.size), ('JPEG', (640, 360)))
                self.assertGreater(image.getpixel((0, 0))[0], 240)
            self.assertFalse(self.shared.streams)

    def test_preview_retains_ownership(self):
        preview = self.shared.handle('preview', {'device_path': CAMERAS['head'], 'channel': 'rgb'})
        preview.call('camera.start', camera_id=CAMERAS['head'], stream_type='color')
        self.assertEqual(self.call()['camera'], 'head')
        self.assertEqual([m for m, _ in self.worker.calls], ['camera.start', 'camera.capture_frame'])
        preview.close()
        self.assertEqual(self.worker.calls[-1][0], 'camera.stop_streams')

    def test_validation_and_no_overwrite(self):
        for name in ('../bad', 'a.jpg', 0, 'a'*101):
            self.assertEqual(self.call(image_name=name)['code'], 'INVALID_ARGUMENT')
        self.assertEqual(self.call(camera='depth')['code'], 'INVALID_CAMERA')
        self.assertEqual(self.call('record')['code'], 'INVALID_ACTION')
        self.assertFalse(self.worker.calls)
        path = Path(self.call(image_name='proof')['file_path'])
        path.write_bytes(b'keep')
        self.worker.calls.clear()
        self.assertEqual(self.call(image_name='proof')['code'], 'FILE_EXISTS')
        self.assertFalse(self.worker.calls)
        self.assertEqual(path.read_bytes(), b'keep')

    def test_cached_frame_cancel_busy_and_restart(self):
        self.worker.age = 5
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self.call)
            self.assertTrue(self.worker.reading.wait(1))
            self.assertEqual(self.call()['code'], 'CAPTURE_IN_PROGRESS')
            self.call('stop')
            self.assertEqual(pending.result(1)['code'], 'CAMERA_UNAVAILABLE')
        self.assertFalse(list(self.root.rglob('*.jpg')))
        self.assertFalse(self.shared.streams)
        self.assertIn('card_not_started', self.call()['error'])
        self.worker.age = 0
        self.call('start')
        self.assertTrue(self.call()['ok'])

    def test_stale_timeout_releases_stream(self):
        self.worker.failure = 'factory_source_stale'
        with patch('vision_capture.time.monotonic', side_effect=[0, 0, 0, 4]):
            self.assertEqual(self.call()['code'], 'CAMERA_UNAVAILABLE')
        self.assertFalse(self.shared.streams)
        self.assertFalse(list(self.root.iterdir()))

    def test_worker_and_storage_failure(self):
        self.worker.failure = 'worker_unavailable'
        self.assertEqual(self.call()['code'], 'CAPTURE_FAILED')
        self.assertFalse(self.shared.streams)
        self.worker.failure = None
        with patch('common.snapshot_archive._publish', side_effect=OSError('disk full')):
            self.assertEqual(self.call()['code'], 'SAVE_FAILED')
        self.assertFalse(self.shared.streams)

    def test_stop_rpc_failure_does_not_leave_an_unreachable_owner(self):
        original = self.worker.call

        def fail_stop(method, **params):
            if method == 'camera.stop_streams':
                raise WorkerError('worker_unavailable')
            return original(method, **params)

        with patch.object(self.worker, 'call', side_effect=fail_stop):
            self.assertEqual(self.call()['code'], 'CAPTURE_FAILED')
        self.assertFalse(list(self.root.iterdir()))
        self.assertTrue(self.call()['ok'])
        self.assertFalse(self.shared.streams)

    def test_waits_for_new_frame_after_loading_and_cached_frame(self):
        original = self.worker.call
        attempts = iter(['loading', 'cached', 'fresh'])

        def read(method, **params):
            if method == 'camera.capture_frame':
                state = next(attempts)
                if state == 'loading':
                    raise WorkerError('factory_source_loading')
                self.worker.age = 1 if state == 'cached' else 0
            return original(method, **params)

        with patch.object(self.worker, 'call', side_effect=read):
            self.assertTrue(self.call()['ok'])
        self.assertIsNone(next(attempts, None))

    def test_registration(self):
        cfg = {'plugins': {'vision_capture': {'enabled': True}}}
        card, = build_plugins(cfg, 'y1', None)
        self.assertEqual(card.get_tool()['name'], 'vision_capture')
        cfg['plugins']['camera'] = {'enabled': True}
        preview, card = build_plugins(cfg, 'y1', None)
        self.assertIs(preview.shared, card.shared)
        self.assertEqual(build_plugins({}, 'y1', None), [])
