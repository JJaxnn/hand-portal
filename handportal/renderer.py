from pathlib import Path

import cv2
import moderngl
import numpy as np

SHADERS = Path(__file__).parent / "shaders"
HISTORY = (480, 270, 48)
DISK_PALETTES = [
    ((1.00, 0.74, 0.38), (1.00, 0.27, 0.04)),
    ((0.62, 0.86, 1.00), (0.08, 0.32, 1.00)),
    ((1.00, 0.72, 0.98), (0.48, 0.12, 0.90)),
    ((0.92, 1.00, 0.62), (0.12, 0.75, 0.28)),
]
REWIND, SLIT_SCAN = 6, 7


class Renderer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.size = None
        self.programs = {
            name: self._program("fullscreen", name)
            for name in (
                "video", "portal", "circle", "blackhole", "flare",
                "bright", "blur", "composite", "present", "canvas",
            )
        }
        self.quads = {k: ctx.vertex_array(p, []) for k, p in self.programs.items()}
        self.lines = self._program("lines", "lines")
        self.line_buffer = ctx.buffer(reserve=4096 * 36, dynamic=True)
        self.line_vao = ctx.vertex_array(
            self.lines, [(self.line_buffer, "4f 1f 4f/i", "in_ends", "in_width", "in_color")]
        )
        self.history = ctx.texture_array(HISTORY, 3)
        self.history.swizzle = "BGR1"
        self.history.repeat_x = self.history.repeat_y = False
        self.history_head = 0
        self.history_len = 0

        self.canvas = None
        self.canvas_reads = []
        self.canvas_ready = False
        self.hole_steps = 128
        self.gpu_ms = 0.0
        self._queries = [ctx.query(time=True) for _ in range(3)]
        self._tick = 0

    def _program(self, vert, frag):
        return self.ctx.program(
            vertex_shader=(SHADERS / f"{vert}.vert").read_text("utf-8"),
            fragment_shader=(SHADERS / f"{frag}.frag").read_text("utf-8"),
        )

    def _target(self, size, dtype="f2"):
        tex = self.ctx.texture(size, 4, dtype=dtype)
        tex.repeat_x = tex.repeat_y = False
        return self.ctx.framebuffer([tex])

    def _resize(self, size):
        if self.size:
            for fbo in (self.scene, self.lensed, self.half_a, self.half_b, self.output):
                fbo.color_attachments[0].release()
                fbo.release()
            self.frame.release()
        self.size = size
        w, h = size
        self.frame = self.ctx.texture(size, 3, alignment=1)
        self.frame.swizzle = "BGR1"
        self.frame.repeat_x = self.frame.repeat_y = False
        self.scene = self._target(size)
        self.lensed = self._target(size)
        self.half_a = self._target((w // 4, h // 4))
        self.half_b = self._target((w // 4, h // 4))
        self.output = self._target(size, "f1")
        self.history_len = 0

    @property
    def aspect(self):
        return self.size[0] / self.size[1] if self.size else 16 / 9

    def upload(self, frame, keep_history):
        h, w = frame.shape[:2]
        if self.size != (w, h):
            self._resize((w, h))
        self.frame.write(np.ascontiguousarray(frame))
        if keep_history:
            hw, hh, layers = HISTORY
            self.history_head = (self.history_head + 1) % layers
            small = cv2.resize(frame, (hw, hh), interpolation=cv2.INTER_AREA)
            self.history.write(small, viewport=(0, 0, self.history_head, hw, hh, 1))
            self.history_len = min(self.history_len + 1, layers)
        else:
            self.history_len = 0

    def _draw(self, name, target, **uniforms):
        prog = self.programs[name]
        for key, value in uniforms.items():
            prog[key] = value
        target.use()
        self.quads[name].render(moderngl.TRIANGLES, vertices=3)

    def _scissor(self, target, lo, hi):
        """Limit drawing to a box given in frame heights. False if it's off screen."""
        w, h = self.size
        x0, y0 = max(int(lo[0] * h), 0), max(int(lo[1] * h), 0)
        x1, y1 = min(int(hi[0] * h) + 1, w), min(int(hi[1] * h) + 1, h)
        if x1 <= x0 or y1 <= y0:
            return False
        target.scissor = (x0, y0, x1 - x0, y1 - y0)
        return True

    def _draw_lines(self, target, rows, glow):
        if not len(rows):
            return
        data = rows.astype("f4").tobytes()
        if len(data) > self.line_buffer.size:
            self.line_buffer.orphan(len(data) * 2)
        self.line_buffer.write(data)
        self.lines["aspect"] = self.aspect
        self.lines["pixel"] = 1.0 / self.size[1]
        self.lines["glow"] = glow
        target.use()
        self.line_vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=len(rows))

    def render(self, settings, portal, hole, circles, glow_lines, overlay, time):
        ctx = self.ctx
        query = self._queries[self._tick % 3]
        if self._tick >= 3:
            # three frames old by now, so reading it doesn't stall
            self.gpu_ms += (query.elapsed / 1e6 - self.gpu_ms) * 0.1
        self._tick += 1
        with query:
            self._render(settings, portal, hole, circles, glow_lines, overlay, time)
        ctx.disable(moderngl.BLEND)

    def _render(self, settings, portal, hole, circles, glow_lines, overlay, time):
        ctx = self.ctx
        ctx.disable(moderngl.BLEND)
        self.frame.use(0)
        self._draw("video", self.scene, frame=0, light=settings.room_light)

        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        if portal.polygon is not None and portal.open > 0.01:
            self._draw_portal(settings, portal, time)
        hot, cold = DISK_PALETTES[settings.hole_color]
        for circle in circles:
            self._draw_circle(circle, hot, cold, time)
        for rows in glow_lines:
            self._draw_lines(self.scene, rows, True)
        # before the black hole, so the skeleton bends together with the hand under it
        self._draw_lines(self.scene, overlay, False)
        ctx.disable(moderngl.BLEND)

        scene = self.scene
        if hole.visible:
            self._draw_hole(settings, hole)
            scene = self.lensed
            ctx.enable(moderngl.BLEND)
            self._draw(
                "flare", self.lensed,
                aspect=self.aspect, center=tuple(hole.pos), radius=hole.radius, roll=hole.roll,
                glow=hole.glow * settings.hole_brightness, burst=hole.burst * settings.hole_brightness,
                wave=-1.0 if hole.wave is None else hole.wave, hot=hot, cold=cold,
            )  # fmt: skip
            ctx.disable(moderngl.BLEND)

        source = scene.color_attachments[0]
        if settings.bloom > 0:
            source.use(0)
            self._draw("bright", self.half_a, source=0)
            for spread in (1.0, 2.2):
                self.half_a.color_attachments[0].use(0)
                self._draw("blur", self.half_b, source=0, direction=(spread, 0.0))
                self.half_b.color_attachments[0].use(0)
                self._draw("blur", self.half_a, source=0, direction=(0.0, spread))
        source.use(0)
        self.half_a.color_attachments[0].use(1)
        self._draw("composite", self.output, scene=0, halo=1, strength=settings.bloom * 1.6)

    def _draw_portal(self, settings, portal, time):
        poly = portal.polygon
        lo, hi = poly.min(axis=0), poly.max(axis=0)
        margin = 0.06
        if not self._scissor(self.scene, lo - margin, hi + margin):
            return
        padded = np.zeros((10, 2), "f4")
        padded[: len(poly)] = poly[:10]
        self.programs["portal"]["points"].write(padded.tobytes())
        self.history.use(1)
        self._draw(
            "portal", self.scene,
            frame=0, history=1, history_head=self.history_head, history_len=self.history_len,
            aspect=self.aspect, count=min(len(poly), 10), center=tuple(poly.mean(axis=0)),
            radius=float((hi - lo)[1] / 2), opened=portal.open, fill=settings.fill,
            detail=settings.detail, intensity=settings.intensity,
            edge_glow=settings.edge_glow, time=time,
        )  # fmt: skip
        self.scene.scissor = None

    def _draw_circle(self, circle, hot, cold, time):
        center, radius = circle["center"], circle["radius"]
        if not self._scissor(self.scene, center - radius * 1.3, center + radius * 1.3):
            return
        # GLSL matrices are column major
        inverse = np.linalg.inv(circle["plane"]).T.astype("f4")
        self.programs["circle"]["to_palm"].write(inverse.tobytes())
        self._draw(
            "circle", self.scene,
            aspect=self.aspect, center=tuple(center), radius=radius, opened=circle["open"],
            time=time, hot=hot, cold=cold,
        )  # fmt: skip
        self.scene.scissor = None

    def _draw_hole(self, settings, hole):
        self.ctx.copy_framebuffer(self.lensed, self.scene)
        reach = hole.REACH * hole.radius
        if not self._scissor(self.lensed, hole.pos - reach, hole.pos + reach):
            return
        hot, cold = DISK_PALETTES[settings.hole_color]
        self.scene.color_attachments[0].use(0)
        self._draw(
            "blackhole", self.lensed,
            scene=0, aspect=self.aspect, center=tuple(hole.pos), radius=hole.radius,
            reach=hole.REACH, roll=hole.roll, tilt=np.radians(settings.hole_tilt),
            phase=hole.phase, brightness=settings.hole_brightness * (0.9 + hole.glow + 1.2 * hole.burst),
            warp=settings.hole_warp, steps=self.hole_steps,
            hot=hot, cold=cold,
        )  # fmt: skip
        self.lensed.scissor = None

    def balance(self, budget_ms=9.0):
        """Trade black hole precision for frame rate on slower GPUs."""
        if self._tick % 20:
            return
        if self.gpu_ms > budget_ms and self.hole_steps > 64:
            self.hole_steps -= 8
        elif self.gpu_ms < budget_ms * 0.5 and self.hole_steps < 160:
            self.hole_steps += 8

    def present(self, screen, viewport):
        screen.use()
        screen.viewport = viewport
        self.output.color_attachments[0].use(0)
        self.programs["present"]["image"] = 0
        self.quads["present"].render(moderngl.TRIANGLES, vertices=3)

    def read_canvas(self, size, flip):
        """RGB frame for the virtual camera, one call late so the GPU never waits."""
        if self.canvas is None or self.canvas.size != size:
            self.canvas = self._target(size, "f1")
            self.canvas_reads = [self.ctx.buffer(reserve=size[0] * size[1] * 3) for _ in range(2)]
            self.canvas_ready = False
        self.ctx.disable(moderngl.BLEND)
        self.output.color_attachments[0].use(0)
        self._draw(
            "canvas", self.canvas,
            image=0, image_aspect=self.aspect, canvas_aspect=size[0] / size[1], flip=flip,
        )  # fmt: skip
        self.canvas.read_into(self.canvas_reads[0], components=3, alignment=1)
        self.canvas_reads.reverse()
        if not self.canvas_ready:
            self.canvas_ready = True
            return None
        return np.frombuffer(self.canvas_reads[0].read(), "u1").reshape(size[1], size[0], 3)

    def read_output(self):
        w, h = self.size
        data = self.output.read(components=3, alignment=1)
        return cv2.cvtColor(np.frombuffer(data, "u1").reshape(h, w, 3), cv2.COLOR_RGB2BGR)
