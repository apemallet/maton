"""Display-independent geometry projections and saved-episode videos."""

from itertools import product
import json
import os
from pathlib import Path
from typing import Any, cast
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

from maton.face import Expression, expressions, strokes
from maton.walker import Face, WalkerConfig


ROLLOUT_HEIGHT_LIMITS = (-1.4, 2.4)  # metres relative to the starting floor
FACE_COLOR = "#fff1b8"


def _face_replay(model: Any, model_path: Path, metadata: dict, saved: Any):
    if "face" in metadata:
        face = Face(**metadata["face"])
    elif ET.parse(model_path).getroot().get("model") == "biped":
        # Archived biped rollouts can use the current anchor and their saved reward.
        walker = Path(__file__).resolve().parents[2] / "configs" / "walkers" / "biped.toml"
        face = WalkerConfig.load(walker).face
    else:
        face = None
    if face is None:
        return None
    return model.body(face.body).id, face, expressions(
        metadata["dt"], saved["rewards"], saved.get("critic_td_error"),
    )


def draw_face(axes: Any, data: Any, body: int, face: Face, expression: Expression = Expression()) -> None:
    for path in strokes(data, body, face, expression):
        axes.plot(*path.T, color=FACE_COLOR, linewidth=1.1, solid_capstyle="round", zorder=4)


def limb_colors(model: Any) -> np.ndarray:
    """Stable per-body brightness offsets; preserve torso, terrain, and alpha."""
    colors = np.array(model.geom_rgba, copy=True)
    # Walker limbs descend from the root torso; terrain belongs to the world.
    bodies = [body for body in range(1, model.nbody) if model.body_parentid[body] != 0]
    for body, brightness in zip(bodies, np.linspace(0.85, 1.15, len(bodies)), strict=True):
        mask = model.geom_bodyid == body
        colors[mask, :3] = np.clip(colors[mask, :3] * brightness, 0, 1)
    return colors


def eye_rays(model: Any, data: Any, count: int, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Planar lidar segments against saved terrain, excluding the walker's body."""
    origin = np.asarray(data.xpos[1])[[0, 2]]
    angle = np.linspace(-np.pi / 2, np.pi / 12, count) - data.qpos[2]
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    # Match the sensor's slab intersection, including nearly parallel rays.
    direction = np.where(np.abs(direction) < 1e-6, 1e-6, direction)
    terrain = model.geom_bodyid == 0
    centers = data.geom_xpos[terrain][:, [0, 2]]
    sizes = model.geom_size[terrain][:, [0, 2]]
    t1 = (centers - sizes - origin) / direction[:, None, :]
    t2 = (centers + sizes - origin) / direction[:, None, :]
    near = np.maximum(np.minimum(t1, t2).max(axis=-1), 0)
    far = np.maximum(t1, t2).min(axis=-1)
    distance = np.minimum(np.where(far >= near, near, np.inf).min(axis=-1), reach)
    return origin, origin + direction * distance[:, None], distance < reach


def draw_eye_rays(model: Any, data: Any, axes: Any, count: int, reach: float) -> None:
    """Faint gold rays; terrain hits brighten and end in a small luminous dot."""
    origin, endpoints, hits = eye_rays(model, data, count, reach)
    for endpoint, hit in zip(endpoints, hits, strict=True):
        proximity = 1 - np.clip(np.linalg.norm(endpoint - origin) / reach, 0, 1)
        axes.plot([origin[0], endpoint[0]], [origin[1], endpoint[1]],
                  color="#ffd78a", linewidth=0.85, alpha=0.24 + 0.22 * proximity if hit else 0.16,
                  solid_capstyle="round", zorder=0.8)
        if hit:
            axes.plot(*endpoint, "o", color="#ffd78a", markersize=7, alpha=0.09,
                      markeredgewidth=0, zorder=3)
            axes.plot(*endpoint, "o", color="#ffd78a", markersize=3.2, alpha=0.95,
                      markeredgewidth=0, zorder=3)


def draw_model(model: Any, data: Any, axes: Any, plane: tuple[int, int] = (0, 2),
               *, colors: np.ndarray | None = None) -> None:
    """Draw sphere, capsule, cylinder, and box silhouettes in a coordinate plane."""
    from matplotlib.patches import Circle, Polygon
    import mujoco

    kinds = mujoco.mjtGeom  # pyright: ignore[reportAttributeAccessIssue]
    coordinates = list(plane)
    for geom in range(model.ngeom):
        kind = int(model.geom_type[geom])
        pos = data.geom_xpos[geom][coordinates]
        matrix = data.geom_xmat[geom].reshape(3, 3)
        size = model.geom_size[geom]
        color = (model.geom_rgba if colors is None else colors)[geom]
        if kind == kinds.mjGEOM_BOX:
            vertices = np.array(list(product((-1, 1), repeat=3))) * size
            points = (vertices @ matrix.T)[:, coordinates] + pos
            silhouette = points[ConvexHull(points).vertices]
            if model.geom_bodyid[geom] == 0:
                # Static terrain: a luminous rim over a subdued blue interior.
                axes.add_patch(Polygon(silhouette, facecolor="#071b24", edgecolor="#39e7ff",
                                       linewidth=1.25, joinstyle="round"))
            else:
                axes.add_patch(Polygon(silhouette, color=color))
        elif kind in (kinds.mjGEOM_CAPSULE, kinds.mjGEOM_CYLINDER):
            direction = matrix[coordinates, 2] * size[1]
            perpendicular = np.array([-direction[1], direction[0]])
            perpendicular = perpendicular / max(np.linalg.norm(perpendicular), 1e-8) * size[0]
            corners = np.array([pos - direction - perpendicular, pos + direction - perpendicular,
                                pos + direction + perpendicular, pos - direction + perpendicular])
            axes.add_patch(Polygon(corners, color=color))
            for endpoint in (pos - direction, pos + direction):
                axes.add_patch(Circle(endpoint, size[0], color=color))
        elif kind == kinds.mjGEOM_SPHERE:
            axes.add_patch(Circle(pos, size[0], color=color))


def trace_episode(episode: Path, digits: int = 4) -> dict[str, Any]:
    """Side-on 2D geometry of a saved episode for the talk's canvas replay.

    Terrain: axis-aligned rectangles `[x0, x1, z0, z1]`. Walker geoms: drawing order far to near
    (camera on -y), each a radius plus 1 (sphere), 2 (capsule axis) or 4 (box outline) points.
    Frame f: `[torso x, torso z, pitch, *points of every geom]`, flattened in geom order.
    """
    import mujoco

    model_path = episode / "model.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))  # pyright: ignore[reportAttributeAccessIssue]
    data = mujoco.MjData(model)  # pyright: ignore[reportAttributeAccessIssue]
    metadata = json.loads((episode / "episode.json").read_text())
    with np.load(episode / "trajectory.npz") as saved:
        positions = saved["qpos"]
        face_replay = _face_replay(model, model_path, metadata, saved)
    kinds = mujoco.mjtGeom  # pyright: ignore[reportAttributeAccessIssue]
    mujoco.mj_forward(model, data)  # pyright: ignore[reportAttributeAccessIssue]
    terrain, walker = [], []
    for geom in range(model.ngeom):
        kind, size = int(model.geom_type[geom]), model.geom_size[geom]
        if model.geom_bodyid[geom] == 0:
            if kind != kinds.mjGEOM_BOX or not np.allclose(data.geom_xmat[geom], np.eye(3).ravel()):
                raise ValueError(f"Terrain geom {geom} must be an axis-aligned box")
            (x, z), (hx, hz) = data.geom_xpos[geom][[0, 2]], size[[0, 2]]
            terrain.append([x - hx, x + hx, z - hz, z + hz])
        elif kind in (kinds.mjGEOM_SPHERE, kinds.mjGEOM_CAPSULE, kinds.mjGEOM_CYLINDER, kinds.mjGEOM_BOX):
            walker.append(geom)
        else:
            raise ValueError(f"Walker geom {geom} has unsupported type {kind}")
    # Planar walkers keep their out-of-plane offset; larger y is farther from the camera.
    walker.sort(key=lambda geom: -data.geom_xpos[geom][1])

    def outline(geom: int) -> np.ndarray:
        kind, size = int(model.geom_type[geom]), model.geom_size[geom]
        position, matrix = data.geom_xpos[geom][[0, 2]], data.geom_xmat[geom].reshape(3, 3)[[0, 2]]
        if kind == kinds.mjGEOM_SPHERE:
            return position[None]
        if kind == kinds.mjGEOM_BOX:
            local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size[[0, 2]]
            return position + local @ matrix[:, [0, 2]].T
        axis = matrix[:, 2] * size[1]
        return np.stack((position - axis, position + axis))

    frames = []
    face_frames = []
    path_lengths = []
    for index, qpos in enumerate(positions):
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)  # pyright: ignore[reportAttributeAccessIssue]
        points = [outline(geom).ravel() for geom in walker]
        torso = data.xpos[1][[0, 2]]
        frames.append(np.round(np.concatenate([torso, qpos[2:3], *points]), digits).tolist())
        if face_replay is not None:
            body, face, expression = face_replay
            paths = strokes(data, body, face, expression[index])
            path_lengths = [len(path) for path in paths]
            face_frames.append(np.round(np.concatenate(paths).ravel(), digits).tolist())
    geoms = [{"radius": 0.0 if int(model.geom_type[geom]) == kinds.mjGEOM_BOX else float(model.geom_size[geom][0]),
              "points": len(outline(geom)), "depth": float(data.geom_xpos[geom][1])} for geom in walker]
    trace = {
        "dt": metadata["dt"],
        "lidar": {"count": metadata.get("lidar_count", 9), "range": metadata.get("lidar_range", 3.0)},
        # Curriculum level 1-based, as in evaluation names and the CLI.
        "episode": {key: metadata[key] for key in ("seed", "level_name", "success", "distance", "steps")
                    if key in metadata} | {"level": metadata["level"] + 1},
        "terrain": np.round(terrain, digits).tolist(),
        "geoms": [{key: round(value, digits) if isinstance(value, float) else value for key, value in geom.items()}
                  for geom in geoms],
        "frames": frames,
    }
    if face_frames:
        trace["face"] = {"paths": path_lengths, "frames": face_frames}
    return trace


def render_episode(episode: Path, output: Path | None = None) -> Path:
    """Side-on geometry projection, portable to machines without an OpenGL display."""
    # imageio's SIGINT preexec hook forces fork(), which is unsafe after JAX
    # starts worker threads. Without that hook Python can use posix_spawn().
    os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")
    import imageio.v2 as imageio
    import mujoco
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.style import context

    output = output or episode / "episode.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    # MuJoCo's compiled bindings are missing exports in its Python type metadata.
    model_path = episode / "model.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))  # pyright: ignore[reportAttributeAccessIssue]
    data = mujoco.MjData(model)  # pyright: ignore[reportAttributeAccessIssue]
    colors = limb_colors(model)
    metadata = json.loads((episode / "episode.json").read_text())
    with np.load(episode / "trajectory.npz") as saved:
        positions, velocities = saved["qpos"], saved["qvel"]
        rewards = saved["rewards"]
        face_replay = _face_replay(model, model_path, metadata, saved)
    dt = metadata["dt"]
    lidar_count, lidar_range = metadata.get("lidar_count", 9), metadata.get("lidar_range", 3.0)
    with context("dark_background"), imageio.get_writer(
        str(output), fps=1 / dt, codec="libx264", macro_block_size=2,
    ) as writer:
        figure = Figure(figsize=(9.6, 5.4), dpi=100)
        canvas = FigureCanvasAgg(figure)
        axes = figure.add_axes((0.04, 0.08, 0.94, 0.84))
        for index, (qpos, qvel) in enumerate(zip(positions, velocities, strict=True)):
            data.qpos[:], data.qvel[:] = qpos, qvel
            mujoco.mj_forward(model, data)  # pyright: ignore[reportAttributeAccessIssue]
            axes.clear()
            center = max(1.5, float(qpos[0]))
            axes.set(xlim=(center - 3, center + 4), ylim=ROLLOUT_HEIGHT_LIMITS,
                     xlabel="distance (m)", ylabel="height (m)", aspect="equal")
            draw_model(model, data, axes, colors=colors)
            draw_eye_rays(model, data, axes, lidar_count, lidar_range)
            if face_replay is not None:
                body, face, expression = face_replay
                draw_face(axes, data, body, face, expression[index])
            score = float(np.sum(rewards[:index]))
            axes.set_title(f"t={index * dt:.2f}s   x={qpos[0]:.2f}m   return={score:.3f}")
            canvas.draw()
            cast(Any, writer).append_data(np.asarray(canvas.buffer_rgba())[..., :3])
    return output
