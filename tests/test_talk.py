import json
from pathlib import Path

import pytest

from maton.talk import PLACEHOLDER, build, media


def deck(tmp_path, body):
    slides = tmp_path / 'slides.html'
    slides.write_text(body)
    template = tmp_path / 'template.html'
    template.write_text(f'<div class="slides">{PLACEHOLDER}</div>')
    return slides, template


def test_media_ignores_prose_mentions(tmp_path):
    slides, _ = deck(tmp_path, '<img src="data/walkers/a.png">\n<video data-src="data/jobs/x/e.mp4" poster="data/p.png">\n'
                               '<p>see data/jobs/y/z.mp4</p>\n')
    assert media(slides) == ['data/jobs/x/e.mp4', 'data/p.png', 'data/walkers/a.png']


def test_build_copies_media_and_inlines_html(tmp_path):
    slides, template = deck(tmp_path, '<section><img src="data/walkers/a.png"> A &amp; B</section>')
    (tmp_path / 'data/walkers').mkdir(parents=True)
    (tmp_path / 'data/walkers/a.png').write_bytes(b'png')
    build(slides, template, tmp_path / 'out', root=tmp_path)
    page = (tmp_path / 'out/index.html').read_text()
    assert '<section><img src="media/walkers/a.png"> A &amp; B</section>' in page
    assert (tmp_path / 'out/media/walkers/a.png').read_bytes() == b'png'


def test_build_rejects_missing_media_and_bad_template(tmp_path):
    slides, template = deck(tmp_path, '<img src="data/missing.png">')
    with pytest.raises(FileNotFoundError):
        build(slides, template, tmp_path / 'out', root=tmp_path)
    template.write_text('no placeholder')
    with pytest.raises(ValueError):
        build(slides, template, tmp_path / 'out2', root=tmp_path)


def test_repository_deck_is_buildable_shape():
    assert Path('talk/template.html').read_text().count(PLACEHOLDER) == 1
    assert all(path.startswith('data/') for path in media(Path('talk/slides.html')))


def test_build_embeds_json_media_in_head(tmp_path):
    slides, template = deck(tmp_path, '<canvas><source data-src="data/jobs/x/trace/e.json"></canvas>')
    template.write_text(f'<html><head></head><body>{PLACEHOLDER}</body></html>')
    (tmp_path / 'data/jobs/x/trace').mkdir(parents=True)
    (tmp_path / 'data/jobs/x/trace/e.json').write_text('{"label": "</script>", "frames": [[1, 2]]}')
    build(slides, template, tmp_path / 'out', root=tmp_path)
    page = (tmp_path / 'out/index.html').read_text()
    head, body = page.split('</head>')
    assert '<script type="application/json" data-media="media/jobs/x/trace/e.json">' in head
    assert '</script>"' not in page and '<\\/script>' in head
    assert json.loads(head.split('data-media="media/jobs/x/trace/e.json">')[1].split('</script>')[0]) == {
        'label': '</script>', 'frames': [[1, 2]]}
    assert '<source data-src="media/jobs/x/trace/e.json">' in body
    assert not (tmp_path / 'out/media/jobs/x/trace/e.json').exists()


def test_draft_skips_missing_media(tmp_path):
    slides, template = deck(tmp_path, '<img src="data/a.png"><canvas><source data-src="data/jobs/x/trace/e.json"></canvas>')
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data/a.png').write_bytes(b'png')
    missing = build(slides, template, tmp_path / 'out', root=tmp_path, draft=True)
    assert missing == ['data/jobs/x/trace/e.json']
    assert (tmp_path / 'out/media/a.png').exists()
    assert '<source data-src="media/jobs/x/trace/e.json">' in (tmp_path / 'out/index.html').read_text()
