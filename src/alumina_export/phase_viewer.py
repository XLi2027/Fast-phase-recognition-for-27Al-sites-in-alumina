"""Interactive PyVista viewer for the alumina phase analysis."""

import csv
import time

import pyvista as pv

from alumina_export._output import atomic_output_path, atomic_text_output
from alumina_export.phase_analysis import PHASE_ORDER
from alumina_export.phase_render import make_cell_edges, make_glyph, update_actor
from alumina_export.phase_rules import COLOR_MAP, RADIUS_MAP


class PhaseViewerApp:
    def __init__(self, paths, analyzer, output_dir, window_size=(1800, 1100), start_frame=0,
                 sphere_resolution=36, *, off_screen=False):
        self.paths = paths
        self.analyzer = analyzer
        self.output_dir = output_dir
        self.frame_count = len(paths)
        self.frame_idx = max(0, min(start_frame, self.frame_count - 1))
        self.cache = {}
        self.actors = {}
        self.visible_oxygen = True
        self.visible_cell = True
        self.sphere_resolution = sphere_resolution

        self.plotter = pv.Plotter(
            window_size=window_size,
            off_screen=off_screen,
            title="Alumina Phase Viewer",
        )
        self.plotter.set_background("#F7F7F4")
        self.loading_actor = None
        self.slider = None

    def run(self):
        self._setup_scene()
        self._setup_controls()
        self.update_frame(self.frame_idx, reset_camera=True)
        self.plotter.show()

    def _setup_scene(self):
        self.plotter.add_axes(line_width=2)
        self.plotter.view_isometric()
        self.plotter.camera.zoom(0.82)

    def _setup_controls(self):
        if self.frame_count > 1:
            self._add_slider()
        self._add_keys()
        self._add_static_help()

    def _add_slider(self):
        kwargs = {
            "callback": self.update_frame,
            "rng": (0, self.frame_count - 1),
            "value": self.frame_idx,
            "title": "Frame",
            "pointa": (0.18, 0.08),
            "pointb": (0.82, 0.08),
        }
        self.slider = self.plotter.add_slider_widget(style="modern", **kwargs)

    def _add_keys(self):
        self.plotter.add_key_event("Right", self.next_frame)
        self.plotter.add_key_event("Left", self.prev_frame)
        self.plotter.add_key_event("Home", self.first_frame)
        self.plotter.add_key_event("End", self.last_frame)
        self.plotter.add_key_event("r", self.reset_view)
        self.plotter.add_key_event("s", self.save_screenshot)
        self.plotter.add_key_event("e", self.export_current_stats)
        self.plotter.add_key_event("o", self.toggle_oxygen)
        self.plotter.add_key_event("c", self.toggle_cell)
        self.plotter.add_key_event("p", self.play_once)

    def _add_static_help(self):
        help_text = (
            "Keys: Left/Right frame   Home/End jump   P play   R reset view\n"
            "      O oxygen on/off   C cell on/off   S screenshot   E export CSV"
        )
        self.plotter.add_text(
            help_text,
            name="help_panel",
            position="lower_left",
            font_size=9,
            color="#333333",
        )

    def update_frame(self, frame_idx, reset_camera=False):
        frame_idx = int(round(float(frame_idx)))
        frame_idx = max(0, min(frame_idx, self.frame_count - 1))
        self.frame_idx = frame_idx

        groups = self._get_groups(frame_idx)
        self._draw_phase_groups(groups)
        self._draw_cell(self.cache[frame_idx][0].structure)
        if self.slider is not None:
            self.slider.GetRepresentation().SetValue(frame_idx)
        self._draw_header(groups)
        self._draw_stats(groups)

        if reset_camera:
            self.plotter.reset_camera()
            self.plotter.view_isometric()
            self.plotter.camera.zoom(0.82)

        self.plotter.render()

    def _get_groups(self, frame_idx):
        if frame_idx not in self.cache:
            self._draw_loading(frame_idx)
            try:
                frame = self.analyzer.analyze(self.paths[frame_idx])
                self.cache[frame_idx] = (frame, frame.groups())
            finally:
                self._remove_loading()
        return self.cache[frame_idx][1]

    def _draw_loading(self, frame_idx):
        self._remove_loading()
        self.loading_actor = self.plotter.add_text(
            f"Calculating phase data...\nFrame {frame_idx + 1}/{self.frame_count}",
            position="lower_right",
            font_size=10,
            color="#222222",
        )
        self.plotter.render()

    def _remove_loading(self):
        if self.loading_actor is not None:
            self.plotter.remove_actor(self.loading_actor, render=False)
            self.loading_actor = None

    def _draw_phase_groups(self, groups):
        for name, coords in groups.items():
            mesh = None
            if name != "O" or self.visible_oxygen:
                mesh = make_glyph(coords, RADIUS_MAP[name], self.sphere_resolution)
            update_actor(
                self.plotter, self.actors, name, mesh, color=COLOR_MAP[name], smooth_shading=True,
                ambient=0.25, diffuse=0.75, specular=0.25, specular_power=20,
            )

    def _draw_cell(self, structure):
        mesh = make_cell_edges(structure) if self.visible_cell else None
        update_actor(self.plotter, self.actors, "cell", mesh, color="#222222", line_width=3)

    def _draw_header(self, groups):
        phase_atoms = sum(len(groups[name]) for name in groups if name != "O")
        oxygen_atoms = len(groups.get("O", []))
        text = (
            f"Alumina Phase Viewer\n"
            f"Frame {self.frame_idx + 1} / {self.frame_count}\n"
            f"{self.paths[self.frame_idx].name}\n"
            f"Al sites: {phase_atoms}    O sites: {oxygen_atoms}\n"
            f"Oxygen: {'on' if self.visible_oxygen else 'off'}    Cell: {'on' if self.visible_cell else 'off'}"
        )
        self.plotter.add_text(
            text,
            name="header_panel",
            position="upper_left",
            font_size=12,
            color="#1F2933",
        )

    def _draw_stats(self, groups):
        lines = ["Phase counts"]
        for name in PHASE_ORDER:
            count = len(groups.get(name, []))
            if count == 0:
                continue
            lines.append(f"{name:<12} {count:>4}")

        if len(lines) == 1:
            lines.append("No phase data")

        self.plotter.add_text(
            "\n".join(lines),
            name="stats_panel",
            position="upper_right",
            font_size=9,
            color="#1F2933",
        )

    def next_frame(self):
        self.update_frame(self.frame_idx + 1)

    def prev_frame(self):
        self.update_frame(self.frame_idx - 1)

    def first_frame(self):
        self.update_frame(0)

    def last_frame(self):
        self.update_frame(self.frame_count - 1)

    def reset_view(self):
        self.plotter.view_isometric()
        self.plotter.reset_camera()
        self.plotter.camera.zoom(0.82)
        self.plotter.render()

    def toggle_oxygen(self):
        self.visible_oxygen = not self.visible_oxygen
        self.update_frame(self.frame_idx)

    def toggle_cell(self):
        self.visible_cell = not self.visible_cell
        self.update_frame(self.frame_idx)

    def save_screenshot(self):
        output = self.output_dir / "screenshots" / f"phase_frame_{self.frame_idx + 1:04d}.png"
        with atomic_output_path(output) as temporary:
            self.plotter.screenshot(str(temporary))
        self.plotter.add_text(
            f"Saved screenshot: {output}",
            name="toast_panel",
            position="lower_right",
            font_size=9,
            color="#333333",
        )
        self.plotter.render()

    def export_current_stats(self):
        groups = self._get_groups(self.frame_idx)
        output = self.output_dir / "exports" / f"phase_counts_frame_{self.frame_idx + 1:04d}.csv"

        with atomic_text_output(output, newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["frame_index", "file", "phase", "count"])
            for name in PHASE_ORDER:
                writer.writerow([self.frame_idx, self.paths[self.frame_idx].name, name, len(groups.get(name, []))])

        self.plotter.add_text(
            f"Exported CSV: {output}",
            name="toast_panel",
            position="lower_right",
            font_size=9,
            color="#333333",
        )
        self.plotter.render()

    def play_once(self):
        for idx in range(self.frame_idx + 1, self.frame_count):
            self.update_frame(idx)
            time.sleep(0.25)
