import random
import time
from pathlib import Path

import cv2
import glfw
import moderngl
import numpy as np
from imgui_bundle import imgui
from imgui_bundle.python_backends.glfw_backend import GlfwRenderer

from . import scene, settings as config, ui
from .capture import Camera, list_cameras, pick_default
from .recorder import Recorder, save_snapshot
from .renderer import REWIND, SLIT_SCAN, Renderer
from .tracking import Tracker
from .virtualcam import DEVICE, FPS, SIZE, VirtualCamera

TITLE = "Hand Portal"
ICON = Path(__file__).parent / "assets" / "icon.png"


class App:
    def __init__(self, video=None, settings=None, visible=True):
        self.video = video
        self.persist = settings is None
        self.settings = settings or config.load()
        self._open_window(visible)

        self.renderer = Renderer(self.ctx)
        self.camera = Camera()
        self.tracker = Tracker(self.camera, self.settings)
        self.recorder = Recorder()
        self.virtual = VirtualCamera()
        self.panel = ui.Panel(self.settings, self.scale)
        self.cameras = []

        self.portal = scene.Portal()
        self.hole = scene.BlackHole()
        self.sparks = scene.Sparks()
        self.lightning = scene.Lightning()
        self.painting = scene.LightPainting()
        self.circles = scene.Circles()
        self.trigger = scene.GestureTrigger()

        self.hands = []
        self.show_panel = True
        self.toast = ("", 0.0)
        self.windowed = None
        self.uploaded = None
        self.clock = 0.0
        self.last = time.perf_counter()

    def _open_window(self, visible):
        if not glfw.init():
            raise RuntimeError("Could not start GLFW")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.SCALE_TO_MONITOR, True)
        glfw.window_hint(glfw.VISIBLE, visible)
        self.window = glfw.create_window(1380, 820, TITLE, None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Hand Portal needs a graphics driver with OpenGL 3.3")
        icon = cv2.imdecode(np.frombuffer(ICON.read_bytes(), "u1"), cv2.IMREAD_UNCHANGED)
        icon = cv2.cvtColor(icon, cv2.COLOR_BGRA2RGBA)
        glfw.set_window_icon(self.window, 1, [(icon.shape[1], icon.shape[0], icon.tolist())])
        glfw.make_context_current(self.window)
        self._limit_fps()
        self.ctx = moderngl.create_context()
        self.scale = glfw.get_window_content_scale(self.window)[0]
        glfw.set_window_size_limits(self.window, 720, 480, glfw.DONT_CARE, glfw.DONT_CARE)

        imgui.create_context()
        imgui.get_io().set_ini_filename("")
        ui.setup_style(self.scale)
        self.gui = GlfwRenderer(self.window)
        forward = self.gui.keyboard_callback

        def on_key(window, key, code, action, mods):
            forward(window, key, code, action, mods)
            if action == glfw.PRESS and not imgui.get_io().want_text_input:
                self.on_key(key)

        glfw.set_key_callback(self.window, on_key)

    def _limit_fps(self):
        # drawing a 30 fps camera 165 times a second just heats the room
        mode = glfw.get_video_mode(glfw.get_primary_monitor())
        glfw.swap_interval(max(1, mode.refresh_rate // 60))

    def notify(self, text, seconds=2.5):
        self.toast = (text, time.perf_counter() + seconds)

    def refresh_cameras(self):
        self.cameras = list_cameras()
        names = [name for name, _ in self.cameras]
        if self.settings.camera not in names:
            self.settings.camera = pick_default(self.cameras)

    def set_virtual(self, on):
        self.virtual.stop()
        self.settings.virtual_camera = on and self.virtual.start()

    def shuffle(self):
        s = self.settings
        s.fill = random.randrange(len(config.FILLS))
        s.hole_color = random.randrange(len(config.DISK_COLORS))
        s.detail = random.random()
        s.speed = random.uniform(0.2, 1.4)
        s.hole_tilt = random.uniform(5, 50)
        s.hole_spin = random.choice((-1, 1)) * random.uniform(0.6, 2.2)
        self.notify(f"{config.FILLS[s.fill]}, {config.DISK_COLORS[s.hole_color]}", 1.2)

    def open_camera(self):
        if self.virtual.active and self.settings.camera == DEVICE:
            # its own output as input would be a feedback loop
            self.set_virtual(False)
        self.camera.open(self.settings.camera, self.settings.frame_size(), self.video)

    def set_fill(self, index):
        self.settings.fill = index % len(config.FILLS)
        self.notify(config.FILLS[self.settings.fill], 1.2)

    def toggle_hole(self):
        self.settings.hole = not self.settings.hole
        self.notify("Black hole on" if self.settings.hole else "Black hole off", 1.2)

    def on_key(self, key):
        s = self.settings
        if glfw.KEY_1 <= key <= glfw.KEY_9:
            self.set_fill(key - glfw.KEY_1)
        elif key == glfw.KEY_B:
            self.toggle_hole()
        elif key == glfw.KEY_T:
            s.show_tracking = not s.show_tracking
        elif key == glfw.KEY_P:
            s.portal = not s.portal
        elif key == glfw.KEY_M:
            s.mirror = not s.mirror
        elif key == glfw.KEY_V:
            self.set_virtual(not self.virtual.active)
            self.notify(self.virtual.error or f"Virtual camera {'on' if self.virtual.active else 'off'}")
        elif key == glfw.KEY_X:
            self.shuffle()
        elif key == glfw.KEY_C:
            self.painting.clear()
        elif key == glfw.KEY_H:
            self.show_panel = not self.show_panel
        elif key == glfw.KEY_S:
            self.snapshot()
        elif key == glfw.KEY_R:
            self.toggle_recording()
        elif key == glfw.KEY_F11:
            self.toggle_fullscreen()
        elif key == glfw.KEY_ESCAPE and self.windowed:
            self.toggle_fullscreen()

    def toggle_fullscreen(self):
        if self.windowed:
            x, y, w, h = self.windowed
            glfw.set_window_monitor(self.window, None, x, y, w, h, glfw.DONT_CARE)
            self.windowed = None
            self.show_panel = True
        else:
            self.windowed = (*glfw.get_window_pos(self.window), *glfw.get_window_size(self.window))
            monitor = glfw.get_primary_monitor()
            mode = glfw.get_video_mode(monitor)
            glfw.set_window_monitor(
                self.window, monitor, 0, 0, mode.size.width, mode.size.height, mode.refresh_rate
            )
            self.show_panel = False
        self._limit_fps()

    def snapshot(self):
        if self.renderer.size:
            path = save_snapshot(self.renderer.read_output())
            self.notify(f"Saved to {path.parent}")

    def toggle_recording(self):
        if self.recorder.active:
            self.recorder.stop()
            self.notify(self.recorder.error or f"Saved to {self.recorder.path.parent}")
        elif self.renderer.size:
            self.recorder.start(self.renderer.size)

    def handle(self, events):
        for event in events:
            if event == "camera":
                self.open_camera()
            elif event == "refresh":
                self.refresh_cameras()
            elif event == "virtual":
                self.set_virtual(self.settings.virtual_camera)
            elif event == "shuffle":
                self.shuffle()
            elif event == "clear":
                self.painting.clear()
            elif event == "snapshot":
                self.snapshot()
            elif event == "record":
                self.toggle_recording()

    def current_frame(self):
        """Frame to show, and the hands that go with it.

        Showing the frame that was just tracked instead of the very newest one
        costs one tracking pass of delay, but the effects sit exactly on the
        fingers. If tracking can't keep up, fall back to the live image.
        """
        seq, frame = self.camera.latest()
        result = self.tracker.result
        self.hands = result.hands if time.perf_counter() - result.time < 0.4 else []
        if self.settings.sync_video and result.frame is not None and seq - result.seq <= 2:
            return result.seq, result.frame
        return seq, frame

    def viewport(self, width, height):
        """Largest box with the camera's aspect ratio next to the panel."""
        left = int(ui.WIDTH * self.scale) if self.show_panel else 0
        aspect = self.renderer.aspect
        w = min(width - left, height * aspect)
        h = w / aspect
        return int(left + (width - left - w) / 2), int((height - h) / 2), int(w), int(h)

    def step(self):
        now = time.perf_counter()
        dt = min(now - self.last, 0.1)
        self.last = now
        s = self.settings
        self.clock += dt * s.speed
        self.camera.mirror = s.mirror

        seq, frame = self.current_frame()
        if frame is not None and seq != self.uploaded:
            self.renderer.upload(frame, s.portal and s.fill in (REWIND, SLIT_SCAN))
            self.uploaded = seq

        if s.gestures:
            gesture = self.trigger.update(self.hands, now)
            if gesture == "rock":
                self.toggle_hole()
            elif gesture == "peace":
                self.set_fill(s.fill + 1)

        if self.renderer.size:
            self.draw_scene(dt)
            if self.recorder.active and self.recorder.size != self.renderer.size:
                self.toggle_recording()
            if self.recorder.due():
                self.recorder.add(self.renderer.read_output())
            if self.virtual.due():
                image = self.renderer.read_canvas(SIZE, s.mirror and s.virtual_unmirror)
                if image is not None:
                    self.virtual.send(image)
        self.draw_window(now)

    def draw_scene(self, dt):
        s, hands = self.settings, self.hands
        self.portal.update(hands, s, dt)
        self.hole.update(hands, s, self.renderer.aspect, dt)
        glow = [self.sparks.update(hands, s.sparks, self.hole if self.hole.visible else None, dt)]
        if s.lightning:
            glow.append(self.lightning.update(hands, dt))
        glow.append(self.painting.update(hands, s.painting, dt))
        circles = self.circles.update(hands, s.circles, dt)
        overlay = scene.tracking_overlay(hands) if s.show_tracking else scene.EMPTY
        self.renderer.render(s, self.portal, self.hole, circles, glow, overlay, self.clock)
        if self.hole.visible:
            self.renderer.balance()

    def draw_window(self, now):
        width, height = glfw.get_framebuffer_size(self.window)
        if not width or not height:
            return
        screen = self.ctx.screen
        screen.use()
        screen.viewport = (0, 0, width, height)
        self.ctx.clear(0.035, 0.034, 0.033)
        x, y, w, h = viewport = self.viewport(width, height)
        if self.renderer.size:
            self.renderer.present(screen, (x, height - y - h, w, h))
        screen.viewport = (0, 0, width, height)

        self.gui.process_inputs()
        imgui.new_frame()
        if self.show_panel:
            self.panel.draw(self)
        if self.settings.show_tracking and self.settings.show_labels and self.renderer.size:
            ui.draw_labels(self.hands, viewport, self.renderer.aspect, self.scale)
        if now < self.toast[1]:
            ui.draw_toast(self.toast[0], viewport, self.scale)
        imgui.render()
        self.gui.render(imgui.get_draw_data())
        if self.show_panel:
            self.handle(self.panel.events)

    def run(self):
        try:
            if not self.video:
                self.refresh_cameras()
            if self.settings.virtual_camera:
                self.set_virtual(True)
            self.open_camera()
            self.tracker.start()
            while not glfw.window_should_close(self.window):
                glfw.poll_events()
                if glfw.get_window_attrib(self.window, glfw.ICONIFIED):
                    if not self.recorder.active and not self.virtual.active:
                        glfw.wait_events_timeout(0.2)
                        continue
                    # a minimised window has no vsync to slow it down
                    time.sleep(0.5 / FPS)
                self.step()
                glfw.swap_buffers(self.window)
        finally:
            self.close()

    def close(self):
        self.recorder.stop()
        self.virtual.stop()
        self.tracker.stop()
        self.camera.close()
        if self.persist:
            config.save(self.settings)
        self.gui.shutdown()
        glfw.terminate()
