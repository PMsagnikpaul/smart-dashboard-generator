import os
import uuid
from pathlib import Path

from django.conf import settings

from .csv_processor import read_csv_bytes


def _storage_dir():
    path = Path(settings.BASE_DIR) / "uploads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _dataset_path(dataset_id):
    try:
        safe_id = str(uuid.UUID(str(dataset_id)))
    except (ValueError, TypeError, AttributeError):
        return None
    return _storage_dir() / f"{safe_id}.csv"


def save_dataset(dataset_id, raw_bytes):
    path = _dataset_path(dataset_id)
    if path is None:
        raise ValueError("Invalid dataset identifier.")
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(raw_bytes)
    os.replace(temporary, path)
    return path


def load_dataset(dataset_id):
    path = _dataset_path(dataset_id)
    if path is None or not path.is_file():
        return None
    try:
        return read_csv_bytes(path.read_bytes())
    except (OSError, ValueError):
        return None


def delete_dataset(dataset_id):
    path = _dataset_path(dataset_id)
    if path and path.exists():
        path.unlink()


def cleanup_expired_datasets(max_age_hours=24):
    """Remove stale local uploads so this prototype does not grow indefinitely."""
    import time

    cutoff = time.time() - max_age_hours * 3600
    folder = _storage_dir()
    for path in folder.glob("*.csv"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass
