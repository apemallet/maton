from pathlib import Path

import imageio.v2 as imageio
import jax
import numpy as np
import pytest

from maton.cli import main
from maton.curriculum import CurriculumConfig
from maton.env import WalkerEnv
from maton.preview import level_boxes, preview_level, preview_walker


@pytest.mark.parametrize('name,neutral', [('basic', True), ('biped', False), ('quadruped', False)])
def test_preview_walker(name, neutral, tmp_path):
    output = tmp_path / 'nested' / f'{name}.png'
    result = preview_walker(Path('configs/walkers') / f'{name}.toml', output, neutral=neutral)
    assert result == output
    frame = imageio.imread(result)
    assert frame.shape == (720, 1800, 4)
    # Each of the three projections must contain visible walker geometry.
    for view in np.array_split(frame, 3, axis=1):
        blue = (view[..., 2].astype(float) > view[..., 0].astype(float) + 50) & (view[..., 0] < 100)
        assert blue.sum() > 100
    if name == "biped":
        face_gold = np.all(frame[..., :3] == [255, 241, 184], axis=-1)
        assert face_gold[:, :600].sum() > 10
        assert not face_gold[:, 600:].any()


def test_cli_preview_default_destination(tmp_path, monkeypatch, capsys):
    walker = Path('configs/walkers/basic.toml').resolve()
    monkeypatch.chdir(tmp_path)
    main(['view-walker', str(walker), '--neutral'])
    assert Path('data/walkers/basic.png').is_file()
    assert Path(capsys.readouterr().out.strip()) == Path('data/walkers/basic.png')


def test_preview_rejects_invalid_structure(tmp_path):
    walker = tmp_path / 'bad.toml'
    walker.write_text('name="broken"\nbodies=[]\n')
    with pytest.raises(ValueError):
        preview_walker(walker, tmp_path / 'bad.png')
    assert not (tmp_path / 'bad.png').exists()


def test_fixed_level_preview_includes_overhead(tmp_path):
    path = Path('configs/evals/duck.toml')
    curriculum = CurriculumConfig.load(path)
    floor, overhead = level_boxes(curriculum, 1, 1000)
    other_floor, other_overhead = level_boxes(curriculum, 1, 1001)
    np.testing.assert_array_equal(floor, other_floor)
    np.testing.assert_array_equal(overhead, other_overhead)
    np.testing.assert_allclose(overhead, [[2, 6, 1.04, 1.26], [8, 14, 1.08, 1.30]])
    assert floor[:, 3].max() == pytest.approx(.08)
    output = tmp_path / 'level.png'
    with pytest.raises(ValueError, match='outside 1..1'):
        preview_level(path, output, level=2, seed=1000)
    assert not output.exists()
    frame = imageio.imread(preview_level(path, output, level=1, seed=1000))
    for color in ([169, 191, 170], [219, 173, 131]):
        assert np.count_nonzero(np.all(frame[..., :3] == color, axis=-1)) > 100


def test_deep_gaps_keep_rollout_framing(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    def check_limits(figure, *args, **kwargs):
        axes = figure.axes[0]
        assert axes.get_ylim() == pytest.approx((-1.9, 2.9))
        left, right = axes.get_xlim()
        assert left < 0 < 8 < right

    monkeypatch.setattr(Figure, 'savefig', check_limits)
    preview_level(Path('configs/curricula/head-hitters.toml'), tmp_path / 'level.png',
                  level=7, seed=1001)


def test_sampled_level_preview_matches_episode_geometry():
    curriculum = CurriculumConfig.load(Path('configs/curricula/head-hitters.toml'))
    env = WalkerEnv(curriculum=curriculum)
    seed, level = 1000, 6
    state = jax.jit(lambda key: env.reset(key, level - 1, replay=False))(jax.random.key(seed))
    model = env.cpu_model(state)
    floor, overhead = level_boxes(curriculum, level, seed)
    assert len(overhead) > 0
    assert len(level_boxes(curriculum, 1, seed)[1]) == 0
    boxes = np.concatenate((floor, overhead))
    x, _, z = model.geom_pos[:len(boxes)].T
    hx, _, hz = model.geom_size[:len(boxes)].T
    np.testing.assert_allclose(boxes, np.column_stack((x - hx, x + hx, z - hz, z + hz)), atol=1e-6)
    different = level_boxes(curriculum, level, seed + 1)
    assert not np.array_equal(boxes, np.concatenate(different))
