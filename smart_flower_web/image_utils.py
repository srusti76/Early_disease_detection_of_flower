"""Image upload validation, sanitization, and organized storage utilities."""
from __future__ import annotations
import io
import uuid
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from config import ALLOWED_EXTENSIONS, MAX_IMAGE_BYTES


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, size, or integrity checks."""


def validate_and_save_image(file: FileStorage | None, upload_root: Path) -> tuple[str, Path]:
    """Validate an uploaded image file and save it under upload_root/YYYY-MM-DD/."""
    if file is None or not file.filename:
        raise ImageValidationError("Please select a flower or bud image to upload.")

    safe_original = secure_filename(file.filename)
    ext = Path(safe_original).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ImageValidationError(
            f"Unsupported image format '{ext or 'none'}'. Allowed formats: {allowed_str}."
        )

    raw_bytes = file.read()
    if not raw_bytes:
        raise ImageValidationError("Uploaded image file is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        max_mb = MAX_IMAGE_BYTES // (1024 * 1024)
        raise ImageValidationError(f"Image size exceeds the {max_mb} MB limit.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise ImageValidationError("The uploaded file is corrupted or not a valid image.")

    now_utc = datetime.now(timezone.utc)
    date_folder = now_utc.strftime("%Y-%m-%d")
    target_dir = Path(upload_root) / date_folder
    target_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(safe_original).stem[:40] or "flower"
    unique_name = f"{now_utc.strftime('%H%M%S')}_{uuid.uuid4().hex[:8]}_{stem}{ext}"
    relative_path = f"{date_folder}/{unique_name}"
    saved_path = target_dir / unique_name
    saved_path.write_bytes(raw_bytes)

    return relative_path, saved_path
