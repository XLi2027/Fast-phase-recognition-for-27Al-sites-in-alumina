from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO


@contextmanager
def atomic_output_path(output: Path) -> Iterator[Path]:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=output.parent, suffix=output.suffix, delete=False) as temporary_file:
            temporary_path = Path(temporary_file.name)
        yield temporary_path
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@contextmanager
def atomic_text_output(output: Path, *, newline: str | None = None) -> Iterator[TextIO]:
    with atomic_output_path(output) as temporary_path:
        with temporary_path.open("w", encoding="utf-8", newline=newline) as stream:
            yield stream
