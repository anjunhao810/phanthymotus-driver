"""On-demand RGB photos using the same stream leases as Y1 camera previews."""
from pathlib import Path
import threading
import time

from camera import DEVICES, LOCATIONS
from common import snapshot_archive as archive
from common.vendor_runtime import action_schema, tool
from device import CameraPlugin, WorkerError

CAMERAS = {LOCATIONS[path]: path for path in DEVICES}
ROOT = Path('/opt/phanthy-motus/data/vision_capture')


class PhotoSource:
    def __init__(self, shared, camera, cancel, owner):
        self.handle = shared.handle(owner, {'device_path': CAMERAS[camera], 'channel': 'rgb'})
        self.cancel = cancel

    def take_frame(self):
        camera_id = self.handle.key[0]
        requested = time.monotonic()
        try:
            self.handle.call('camera.start', camera_id=camera_id, stream_type='color')
            while not self.cancel.is_set() and time.monotonic() - requested < 3:
                before = time.monotonic()
                try:
                    frame = self.handle.call('camera.capture_frame', camera_id=camera_id,
                                             stream_id='color')
                except WorkerError as exc:
                    if not any(s in str(exc) for s in ('factory_source_loading', 'factory_source_stale')):
                        raise
                else:
                    # Age is sampled inside the RPC. Using its start as the
                    # reference safely excludes frames cached before this call.
                    age = frame.get('transport', {}).get('receive_age_s')
                    if type(age) in (float, int) and 0 <= age < before - requested:
                        if self.cancel.is_set() or time.monotonic() - requested >= 3:
                            raise archive.FrameUnavailable('capture cancelled or timed out')
                        jpeg = CameraPlugin._jpeg(frame['data_bytes'], frame['width'], frame['height'],
                                                  frame['step'], frame['encoding'])
                        break
                self.cancel.wait(0.05)
            else:
                raise archive.FrameUnavailable('capture cancelled or no fresh RGB frame')
        finally:
            self.handle.close()
        if self.cancel.is_set():
            raise archive.FrameUnavailable('capture cancelled')
        return archive.Frame(jpeg, None)  # Source and host clocks need not agree.


class VisionCapture:
    def __init__(self, shared, root=ROOT):
        self.shared = shared
        self.root = root
        self.lock = threading.Lock()
        # Reuse one non-string owner across serialized shots. If the final
        # stop RPC fails, a subsequent close can release the same lease.
        self.owner = object()
        self.pending = None
        self.running = False

    def get_tool(self):
        schema = action_schema({
            'start': ([], '启用拍照，按需打开相机。'),
            'info': ([], '查询启用状态与可选相机。'),
            'capture_photo': (['camera', 'image_name'], '拍摄一张原始尺寸 RGB 照片，保存为 JPEG。'),
            'stop': ([], '停止接收请求并取消等待中的取帧。'),
        }, {
            'camera': {'type': 'string', 'enum': list(CAMERAS), 'default': 'head',
                       'description': '头部、左腕或右腕 RGB 相机。'},
            'image_name': {'type': 'string', 'description': '可选文件名，不含扩展名。同名拒绝覆盖。'},
        })
        return tool('vision_capture', 'actuator', 'Y1 单次拍照，无需预先启动相机预览。', schema)

    def start(self):
        with self.lock:
            self.running = True
            return archive.ok('ready')

    def stop(self):
        with self.lock:
            self.running = False
            if self.pending:
                self.pending.set()
            return archive.ok('idle')

    def dispatch(self, action, args):
        if action == 'start':
            return self.start()
        if action == 'stop':
            return self.stop()
        with self.lock:
            if action == 'info':
                return archive.ok('ready' if self.running else 'idle', cameras=list(CAMERAS),
                                  capturing=self.pending is not None)
            if action != 'capture_photo':
                return archive.error('INVALID_ACTION', 'unsupported action')
            if not self.running:
                return archive.error('NOT_STARTED', 'card_not_started')
            if self.pending:
                return archive.error('CAPTURE_IN_PROGRESS', 'another capture is in progress')
            camera = args.get('camera', 'head')
            if not isinstance(camera, str) or camera not in CAMERAS:
                return archive.error('INVALID_CAMERA', 'select head, left_wrist or right_wrist')
            name = args.get('image_name')
            if name is not None and not isinstance(name, str):
                return archive.error('INVALID_ARGUMENT', archive.NAME_RULE)
            self.pending = cancel = threading.Event()
        try:
            source = PhotoSource(self.shared, camera, cancel, self.owner)
            result = archive.save_photo(source, self.root / 'cruzr_y1', name)
            if result['ok']:
                result['channel_reply_path'] = archive.build_channel_path(result['file_path'], self.root)
                result['camera'] = camera
            return result
        finally:
            with self.lock:
                self.pending = None
