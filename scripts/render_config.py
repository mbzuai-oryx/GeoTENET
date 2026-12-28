"""Fill ${VAR} placeholders of a config template from the environment: render_config.py <template> <output>."""
import os
import re
import sys
from pathlib import Path

PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def render(text, env=os.environ):
    missing = sorted({m.group(1) for m in PLACEHOLDER.finditer(text) if m.group(1) not in env})
    if missing:
        raise SystemExit("render_config: unset variables: " + ", ".join(missing))
    return PLACEHOLDER.sub(lambda m: env[m.group(1)], text)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(source.read_text()))


if __name__ == "__main__":
    main()
