"""Inspect walker and course geometry without a policy, MJX, or a display server."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from maton.curriculum import CurriculumConfig
from maton.rendering import ROLLOUT_HEIGHT_LIMITS, draw_face, draw_model
from maton.terrain import course_boxes, rectangle_count, sample_terrain
from maton.walker import WalkerConfig


def level_boxes(curriculum: CurriculumConfig, level: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return floor and overhead bounds for a 1-based level and an episode seed."""
    import jax

    if not 1 <= level <= len(curriculum.levels):
        raise ValueError(f'Level {level} is outside 1..{len(curriculum.levels)}')
    if seed < 0:
        raise ValueError('Seed must be nonnegative')
    config = curriculum.levels[level - 1].terrain
    # Match the terrain subkey used by WalkerEnv.reset for this episode.
    terrain_key, _, _ = jax.random.split(jax.random.key(seed), 3)
    terrain = sample_terrain(terrain_key, config, head_hitters=curriculum.has_head_hitters)
    boxes = np.asarray(course_boxes(terrain, config, curriculum.floor_bottom))
    count = rectangle_count(config)
    overhead = boxes[count:]
    if curriculum.has_head_hitters:
        overhead = overhead[np.asarray(terrain[:, 5]) > 0]
    return boxes[:count], overhead


def preview_level(path: Path, output: Path, *, level: int, seed: int) -> Path:
    """Save the whole course with the rollout camera's height range plus padding."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    curriculum = CurriculumConfig.load(path)
    floor, overhead = level_boxes(curriculum, level, seed)
    course = curriculum.levels[level - 1]
    figure = Figure(figsize=(15, 5), dpi=140, layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    edges = np.concatenate((floor[:1, 0], floor[:, 1]))
    axes.stairs(floor[:, 3], edges, baseline=curriculum.floor_bottom, fill=True,
                facecolor='#a9bfaa', edgecolor='#355a43', linewidth=1)
    for left, right, bottom, top in overhead:
        axes.add_patch(Rectangle((left, bottom), right - left, top - bottom,
                                 facecolor='#dbad83', edgecolor='#884b2e', linewidth=1))
    for x, label in ((0, 'Start'), (course.terrain.length, 'Finish')):
        axes.axvline(x, color='#52677b', linestyle='--', linewidth=1)
        axes.annotate(label, (x, 1), xycoords=('data', 'axes fraction'), xytext=(0, 4),
                      textcoords='offset points', ha='center', va='bottom', fontsize=9)
    bottom, top = ROLLOUT_HEIGHT_LIMITS
    padding = .5  # metres of extra vertical context on each side
    axes.set(xlim=(edges[0] - .2, edges[-1] + .2), ylim=(bottom - padding, top + padding),
             xlabel='Distance (m)', ylabel='Elevation (m)')
    axes.set_facecolor('#eef3f7')
    axes.set_axisbelow(True)
    axes.grid(alpha=.25)
    title = course.name if course.name == path.stem else f'{path.stem} · {course.name}'
    figure.suptitle(f'{title} · Level {level} · Seed {seed}')
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format='png')
    return output


def preview_walker(path: Path, output: Path | None = None, *, neutral: bool = False) -> Path:
    """Save labeled side/front/top projections of the assembled walker as a PNG."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    walker = WalkerConfig.load(path)
    xml = ET.Element('mujoco', model=walker.name)
    ET.SubElement(xml, 'compiler', angle='radian')
    walker.assemble(ET.SubElement(xml, 'worldbody'), ET.SubElement(xml, 'actuator'), ET.SubElement(xml, 'sensor'))
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))  # pyright: ignore[reportAttributeAccessIssue]
    data = mujoco.MjData(model)  # pyright: ignore[reportAttributeAccessIssue]
    if neutral:
        for joint in walker.motors:
            motor = joint.motor
            assert motor is not None
            index = model.joint(joint.name).qposadr[0]
            data.qpos[index] = sum(motor.target_range) / 2 if motor.neutral is None else motor.neutral
    mujoco.mj_forward(model, data)  # pyright: ignore[reportAttributeAccessIssue]

    joint_count = model.njnt - 3
    legend_rows = (joint_count + 3) // 4
    footer = .19 + max(0, legend_rows - 2) * .035
    figure = Figure(figsize=(15, 6 + max(0, legend_rows - 2) * .25), dpi=120)
    figure.subplots_adjust(left=.05, right=.98, bottom=footer, top=.8, wspace=.25)
    FigureCanvasAgg(figure)
    motor_names = {joint.name for joint in walker.motors}
    # Bounding spheres safely include all geometry, regardless of pose or shape.
    low = np.min(data.geom_xpos - model.geom_rbound[:, None], axis=0)
    high = np.max(data.geom_xpos + model.geom_rbound[:, None], axis=0)
    for index, (title, plane, labels) in enumerate([
        ('Side', (0, 2), ('x (m)', 'z (m)')),
        ('Front', (1, 2), ('y (m)', 'z (m)')),
        ('Top', (0, 1), ('x (m)', 'y (m)')),
    ]):
        axes = figure.add_subplot(1, 3, index + 1)
        draw_model(model, data, axes, plane)
        if plane == (0, 2) and walker.face is not None:
            draw_face(axes, data, model.body(walker.face.body).id, walker.face)
        anchors = {}
        for joint_id in range(3, model.njnt):
            position = tuple(np.round(data.xanchor[joint_id][list(plane)], 6))
            anchors.setdefault(position, []).append(joint_id)
        for position, joint_ids in anchors.items():
            powered = any(model.joint(j).name in motor_names for j in joint_ids)
            color = '#b34800' if powered else '#565656'
            axes.plot(*position, 'o', color=color, markersize=4)
            label = ','.join(str(j - 2) for j in joint_ids)
            axes.annotate(label, position, xytext=(6, 6), textcoords='offset points',
                          fontsize=9, color=color, bbox=dict(facecolor='white', alpha=.85, edgecolor='none', pad=1))
        margin = .15
        limits_low, limits_high = low[list(plane)] - margin, high[list(plane)] + margin
        if plane[1] == 2:
            limits_low[1] = min(-.05, limits_low[1])
            axes.axhline(0, color='#6e8062', linewidth=1)
        axes.set(xlim=(limits_low[0], limits_high[0]), ylim=(limits_low[1], limits_high[1]),
                 aspect='equal', xlabel=labels[0], ylabel=labels[1], title=title)
        axes.set_facecolor('#eef3f7')
        axes.grid(alpha=.2)
    pose = 'neutral motor targets' if neutral else 'zero joint angles'
    figure.suptitle(f'{walker.name} · {pose}\n'
                   f'{len(walker.bodies)} bodies · {model.njnt - 3} hinges · {model.nu} motors\n'
                   'Orange: motor joints · Gray: passive joints', fontsize=12)
    handles = [Line2D([], [], marker='o', linestyle='',
                      color='#b34800' if model.joint(j).name in motor_names else '#565656',
                      label=f'{j - 2}: {model.joint(j).name}') for j in range(3, model.njnt)]
    figure.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8)
    output = output or Path('data/walkers') / f'{walker.name}.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format='png')
    return output
