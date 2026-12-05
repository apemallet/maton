"""Build the reveal.js talk: inline the HTML slides, copy referenced data/ media.

JSON media is embedded in <head> instead (`<script type="application/json" data-media="media/...">`):
browsers refuse `fetch` from a deck opened as a local file.
A draft build skips media that is not on disk yet; the deck shows a placeholder in its place.
"""

import json
from pathlib import Path
import re
import shutil
import sys

# Only attribute references (`src="data/..."`, `poster=`, `data-src=`) count; prose mentions do not.
MEDIA = re.compile(r'(?<=\ssrc=")data/[^"]+|(?<=\sposter=")data/[^"]+|(?<=\sdata-src=")data/[^"]+')
PLACEHOLDER = '{{slides}}'


def media(slides: Path) -> list[str]:
    """Repository-relative data/ artifacts the deck needs; Snakemake builds them first."""
    return sorted(set(MEDIA.findall(slides.read_text(encoding='utf-8'))))


def build(slides: Path, template: Path, output: Path, root: Path = Path('.'), draft: bool = False) -> list[str]:
    """Write the deck to `output`; returns the media a draft skipped."""
    page = template.read_text(encoding='utf-8')
    if page.count(PLACEHOLDER) != 1:
        raise ValueError(f'{template} must contain {PLACEHOLDER} exactly once')
    output.mkdir(parents=True, exist_ok=True)
    embedded, missing = [], []
    for path in media(slides):
        source = root / path
        if not source.is_file():
            if not draft:
                raise FileNotFoundError(source)
            missing.append(path)
            continue
        served = 'media/' + path.removeprefix('data/')
        if source.suffix == '.json':
            # `</` inside a string would close the script element; `<\/` is the same JSON.
            content = json.dumps(json.loads(source.read_text(encoding='utf-8')), separators=(',', ':')).replace('</', '<\\/')
            embedded.append(f'<script type="application/json" data-media="{served}">{content}</script>')
            continue
        target = output / served
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    text = MEDIA.sub(lambda match: 'media/' + match.group(0).removeprefix('data/'), slides.read_text(encoding='utf-8'))
    page = page.replace(PLACEHOLDER, text)
    # In <head>, so the data is parsed before the deck's own scripts run.
    scripts = ''.join(line + '\n' for line in embedded)
    page = page.replace('</head>', scripts + '</head>', 1) if '</head>' in page else scripts + page
    (output / 'index.html').write_text(page, encoding='utf-8')
    return missing


def main() -> None:
    import argparse
    import tempfile
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('slides', 'template', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--draft', action='store_true', help='skip media not yet on disk')
    args = parser.parse_args()
    # Stage beside the destination; publish only a complete deck.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.talk-', dir=args.output.parent) as temporary:
        stage = Path(temporary) / 'deck'
        missing = build(args.slides, args.template, stage, draft=args.draft)
        stage.rename(args.output)
    if missing:
        print(f'draft: {len(missing)} media pending:', *missing, sep='\n  ', file=sys.stderr)


if __name__ == '__main__':
    main()
