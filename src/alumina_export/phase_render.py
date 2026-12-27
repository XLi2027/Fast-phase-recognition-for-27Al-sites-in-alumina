"""PyVista geometry and animation for alumina phase frames."""

import numpy as np
import pyvista as pv

from alumina_export._output import atomic_output_path
from alumina_export.phase_rules import COLOR_MAP, RADIUS_MAP


def make_glyph(coords, radius, resolution):
    if len(coords) == 0:
        return None
    points = pv.PolyData(coords)
    points["radius"] = np.full(len(coords), radius, dtype=float)
    sphere = pv.Sphere(theta_resolution=resolution, phi_resolution=resolution)
    return points.glyph(scale="radius", orient=False, geom=sphere)


def make_cell_edges(structure):
    a, b, c = structure.lattice.matrix
    origin = np.zeros(3)
    p110, p101, p011, p111 = a + b, a + c, b + c, a + b + c
    edge_pairs = [
        (origin, a), (origin, b), (origin, c),
        (a, p110), (a, p101), (b, p110), (b, p011), (c, p101), (c, p011),
        (p110, p111), (p101, p111), (p011, p111),
    ]
    return pv.merge([pv.Line(start, end) for start, end in edge_pairs])


def update_actor(plotter, actors, name, mesh, **style):
    actor = actors.get(name)
    if mesh is None:
        if actor is not None:
            plotter.remove_actor(actors.pop(name), render=False)
    elif actor is not None:
        actor.mapper.SetInputData(mesh)
    else:
        actors[name] = plotter.add_mesh(mesh, name=name, reset_camera=False, render=False, **style)


def write_phase_change_gif(paths, analyzer, output, *, fps, zoom, show_legend):
    with atomic_output_path(output) as temporary:
        plotter = pv.Plotter(off_screen=True)
        try:
            plotter.set_background("white")
            if show_legend:
                plotter.add_legend(list(COLOR_MAP.items()), size=(0.25, 0.75))
            plotter.open_gif(str(temporary), fps=fps)
            actors = {}
            for index, path in enumerate(paths):
                print(f"Rendering frame {index + 1}/{len(paths)}: {path.name}", flush=True)
                frame = analyzer.analyze(path)
                for name, coords in frame.groups().items():
                    mesh = make_glyph(coords, RADIUS_MAP[name], 24)
                    update_actor(plotter, actors, name, mesh, color=COLOR_MAP[name], smooth_shading=True)
                update_actor(plotter, actors, "cell", make_cell_edges(frame.structure), color="black", line_width=3)
                plotter.add_text(
                    f"Frame: {index + 1}/{len(paths)}\n{path.name}", name="frame_label",
                    position="upper_left", font_size=10, color="black",
                )
                if index == 0:
                    plotter.view_isometric()
                    plotter.reset_camera()
                    plotter.camera.zoom(zoom)
                plotter.write_frame()
        finally:
            plotter.close()
    print(f"GIF saved to {output}")
