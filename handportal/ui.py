import os
from pathlib import Path

from imgui_bundle import ImVec2, ImVec4, imgui, imgui_toggle

from .scene import LEFT_COLOR, RIGHT_COLOR
from .settings import DISK_COLORS, FILLS, RESOLUTIONS, SHAPES
from .virtualcam import DEVICE

WIDTH = 336
ACCENT = ImVec4(1.00, 0.69, 0.30, 1.0)
DIM = ImVec4(0.58, 0.57, 0.55, 1.0)
WARN = ImVec4(1.00, 0.45, 0.36, 1.0)
DARK = ImVec4(0.10, 0.08, 0.06, 1.0)


def setup_style(scale):
    font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "segoeui.ttf"
    if font.exists():
        imgui.get_io().fonts.add_font_from_file_ttf(str(font), 17 * scale)

    style = imgui.get_style()
    imgui.style_colors_dark()
    style.window_rounding = 0
    style.window_border_size = 0
    style.frame_rounding = 5
    style.grab_rounding = 5
    style.popup_rounding = 5
    style.scrollbar_size = 10
    style.window_padding = ImVec2(16, 14)
    style.frame_padding = ImVec2(9, 5)
    style.item_spacing = ImVec2(8, 7)
    style.scale_all_sizes(scale)

    def paint(name, r, g, b, a=1.0):
        style.set_color_(getattr(imgui.Col_, name), ImVec4(r, g, b, a))

    paint("window_bg", 0.075, 0.072, 0.070)
    paint("popup_bg", 0.10, 0.097, 0.095)
    paint("text", 0.93, 0.92, 0.90)
    paint("separator", 0.17, 0.165, 0.16)
    paint("frame_bg", 0.15, 0.145, 0.14)
    paint("frame_bg_hovered", 0.20, 0.19, 0.18)
    paint("frame_bg_active", 0.24, 0.22, 0.20)
    paint("button", 0.17, 0.165, 0.16)
    paint("button_hovered", 0.25, 0.235, 0.22)
    paint("button_active", 0.32, 0.29, 0.26)
    paint("header", 0.24, 0.22, 0.20)
    paint("header_hovered", 0.28, 0.26, 0.24)
    paint("header_active", 0.32, 0.29, 0.26)
    paint("check_mark", 1.00, 0.69, 0.30)  # also the toggles
    paint("slider_grab", 1.00, 0.69, 0.30)
    paint("slider_grab_active", 1.00, 0.78, 0.48)
    paint("scrollbar_bg", 0, 0, 0, 0)


class Panel:
    """Draws the side panel. Things the app has to act on come back as strings."""

    def __init__(self, settings, scale):
        self.s = settings
        self.scale = scale
        self.events = []

    def _toggle(self, label, name):
        s = self.s
        height = imgui.get_frame_height() * 0.72
        value = getattr(s, name)
        right = imgui.get_cursor_pos_x() + imgui.get_content_region_avail().x
        imgui.align_text_to_frame_padding()
        imgui.text(label)
        imgui.same_line(right - height * 1.8)
        imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + imgui.get_frame_height() * 0.14)
        _, value = imgui_toggle.toggle(f"##{name}", value, size=ImVec2(height * 1.8, height))
        setattr(s, name, value)
        return value

    def _slider(self, label, name, lo, hi):
        imgui.align_text_to_frame_padding()
        imgui.text_colored(DIM, label)
        imgui.same_line(104 * self.scale)
        imgui.set_next_item_width(-1)
        _, value = imgui.slider_float(f"##{name}", getattr(self.s, name), lo, hi, "")
        setattr(self.s, name, value)

    def _choices(self, name, options, columns):
        gap = imgui.get_style().item_spacing.x * 0.6
        width = (imgui.get_content_region_avail().x - gap * (columns - 1)) / columns
        for i, option in enumerate(options):
            if i % columns:
                imgui.same_line(0, gap)
            picked = getattr(self.s, name) == i
            if picked:
                imgui.push_style_color(imgui.Col_.button, ACCENT)
                imgui.push_style_color(imgui.Col_.button_hovered, ACCENT)
                imgui.push_style_color(imgui.Col_.text, DARK)
            if imgui.button(f"{option}##{name}", ImVec2(width, 0)):
                setattr(self.s, name, i)
            if picked:
                imgui.pop_style_color(3)

    def draw(self, app):
        self.events = []
        s = self.s
        height = imgui.get_io().display_size.y
        imgui.set_next_window_pos(ImVec2(0, 0))
        imgui.set_next_window_size(ImVec2(WIDTH * self.scale, height))
        flags = imgui.WindowFlags_
        imgui.begin(
            "Hand Portal", None,
            flags.no_title_bar | flags.no_resize | flags.no_move | flags.no_saved_settings,
        )  # fmt: skip

        self._status(app)
        self._section()
        self._camera(app)

        self._section()
        was = s.virtual_camera
        if self._toggle("Virtual camera", "virtual_camera"):
            self._hint(f'Pick "{DEVICE}" as your camera in Discord, Zoom or OBS.')
            self._toggle("Unmirror for others", "virtual_unmirror")
        elif app.virtual.error:
            self._hint(app.virtual.error, WARN)
        if s.virtual_camera != was:
            self.events.append("virtual")

        self._section()
        if self._toggle("Show hand tracking", "show_tracking"):
            self._toggle("Hand labels", "show_labels")
        self._slider("Smoothing", "smoothing", 0, 1)

        self._section()
        if self._toggle("Black hole", "hole"):
            self._choices("hole_color", DISK_COLORS, 4)
            self._hint("Close your hands to squeeze it, open them to let it go.")
            self._toggle("Follow hands", "hole_follow")
            self._slider("Size", "hole_size", 0.4, 2.5)
            self._slider("Spin", "hole_spin", -3, 3)
            self._slider("Tilt", "hole_tilt", 2, 85)
            self._slider("Brightness", "hole_brightness", 0.1, 2)
            self._slider("Bend room", "hole_warp", 0, 1)

        self._section()
        if self._toggle("Portal", "portal"):
            self._choices("fill", FILLS, 3)
            imgui.spacing()
            self._choices("shape", SHAPES, 2)
            self._slider("Detail", "detail", 0, 1)
            self._slider("Intensity", "intensity", 0, 1)
            self._slider("Speed", "speed", 0, 2)
            self._slider("Edge glow", "edge_glow", 0, 1)

        self._section()
        self._toggle("Lightning", "lightning")
        self._toggle("Sparks", "sparks")
        self._toggle("Palm circles", "circles")
        if self._toggle("Light painting", "painting"):
            self._hint("Pinch to draw.")
            imgui.same_line()
            if imgui.small_button("Clear (C)"):
                self.events.append("clear")
        self._slider("Bloom", "bloom", 0, 1)
        self._slider("Room light", "room_light", 0.1, 1.9)
        self._toggle("Gesture control", "gestures")
        if s.gestures:
            self._hint("Hold a peace sign for the next portal effect, or rock horns for the black hole.")
        if imgui.button("Shuffle the look (X)", ImVec2(-1, 0)):
            self.events.append("shuffle")

        self._section()
        half = ImVec2((imgui.get_content_region_avail().x - imgui.get_style().item_spacing.x) / 2, 0)
        if imgui.button("Snapshot (S)", half):
            self.events.append("snapshot")
        imgui.same_line()
        if app.recorder.active:
            imgui.push_style_color(imgui.Col_.button, WARN)
            imgui.push_style_color(imgui.Col_.text, DARK)
            secs = int(app.recorder.elapsed)
            if imgui.button(f"Stop {secs // 60}:{secs % 60:02d}###record", half):
                self.events.append("record")
            imgui.pop_style_color(2)
        elif imgui.button("Record (R)###record", half):
            self.events.append("record")
        imgui.spacing()
        imgui.text_colored(DIM, "H hide panel   F11 full screen\nB black hole   T tracking   1-9 effects\nV virtual camera")
        imgui.end()

    def _hint(self, text, color=DIM):
        imgui.push_text_wrap_pos(0)
        imgui.text_colored(color, text)
        imgui.pop_text_wrap_pos()

    def _section(self):
        imgui.spacing()
        imgui.separator()
        imgui.spacing()

    def _status(self, app):
        if app.tracker.error:
            imgui.push_text_wrap_pos(0)
            imgui.text_colored(WARN, app.tracker.error)
            imgui.pop_text_wrap_pos()
            return
        if app.camera.status:
            imgui.push_text_wrap_pos(0)
            imgui.text_colored(WARN, app.camera.status)
            imgui.pop_text_wrap_pos()
        elif not app.tracker.ready:
            imgui.text_colored(DIM, "Loading hand tracking...")
        else:
            n = len(app.hands)
            imgui.text_colored(ACCENT if n else DIM, ["No hands in view", "1 hand", "2 hands"][min(n, 2)])
        imgui.text_colored(
            DIM, f"Camera {app.camera.fps:.0f} fps   Tracking {app.tracker.ms:.0f} ms   GPU {app.renderer.gpu_ms:.1f} ms"
        )

    def _camera(self, app):
        s = self.s
        names = [name for name, _ in app.cameras]
        imgui.set_next_item_width(-1)
        if imgui.begin_combo("##camera", s.camera or "Choose a camera"):
            for name in names:
                if imgui.selectable(name, name == s.camera)[0]:
                    s.camera = name
                    self.events.append("camera")
            imgui.separator()
            if imgui.selectable("Look for cameras again", False)[0]:
                self.events.append("refresh")
            imgui.end_combo()
        imgui.set_next_item_width(130 * self.scale)
        changed, index = imgui.combo("##resolution", RESOLUTIONS.index(s.resolution), RESOLUTIONS)
        if changed:
            s.resolution = RESOLUTIONS[index]
            self.events.append("camera")
        imgui.same_line(178 * self.scale)
        self._toggle("Mirror", "mirror")


def draw_labels(hands, viewport, aspect, scale):
    """Name tags next to the wrists, drawn over the video."""
    x, y, w, h = viewport
    draw = imgui.get_background_draw_list()
    for hand in hands:
        r, g, b = LEFT_COLOR if hand.label == "Left" else RIGHT_COLOR
        text = f"{hand.label} {hand.score:.0%}" + (f"  {hand.gesture}" if hand.gesture else "")
        size = imgui.calc_text_size(text)
        px = x + hand.points[0][0] / aspect * w - size.x / 2
        py = y + hand.points[0][1] * h + 14 * scale
        px = min(max(px, x + 8), x + w - size.x - 8)
        py = min(max(py, y + 4), y + h - size.y - 6)
        pad = 5 * scale
        draw.add_rect_filled(
            ImVec2(px - pad * 1.4, py - pad * 0.6), ImVec2(px + size.x + pad * 1.4, py + size.y + pad * 0.6),
            imgui.get_color_u32(ImVec4(0.05, 0.05, 0.05, 0.75)), pad,
        )  # fmt: skip
        draw.add_text(ImVec2(px, py), imgui.get_color_u32(ImVec4(r, g, b, 1)), text)


def draw_toast(text, viewport, scale):
    x, y, w, _ = viewport
    draw = imgui.get_foreground_draw_list()
    size = imgui.calc_text_size(text)
    px, py, pad = x + (w - size.x) / 2, y + 22 * scale, 10 * scale
    draw.add_rect_filled(
        ImVec2(px - pad, py - pad * 0.6), ImVec2(px + size.x + pad, py + size.y + pad * 0.6),
        imgui.get_color_u32(ImVec4(0.07, 0.07, 0.07, 0.88)), pad * 0.6,
    )  # fmt: skip
    draw.add_text(ImVec2(px, py), imgui.get_color_u32(ImVec4(0.93, 0.92, 0.90, 1)), text)
