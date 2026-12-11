from pathlib import Path
from urllib.parse import urlsplit

ROOT_DIR = Path(__file__).resolve().parents[1]


def resolve_path(config_path: str | Path) -> Path:
    """Resolve a local repository-relative or absolute path."""
    if not isinstance(config_path, (str, Path)) or not str(config_path).strip():
        raise ValueError("Expected a nonempty local path")
    return (ROOT_DIR / config_path).resolve()


def resolve_local_file(file_path):
    """Resolve an existing local file from the repository root."""
    if urlsplit(str(file_path)).scheme or "$" in str(file_path):
        raise ValueError(f"file_path must be local: {file_path}")
    path = resolve_path(file_path)
    if not path.is_file():
        if not path.exists():
            raise FileNotFoundError(path)
        raise ValueError(f"file_path must be a file: {path}")
    return path
