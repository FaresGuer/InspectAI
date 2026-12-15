"""Bound and validate incoming files before inference or indexing."""

import hashlib
import unicodedata
from pathlib import Path, PureWindowsPath

from fastapi import HTTPException, UploadFile
from PIL import Image
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

IMAGE_TYPES = {
    ".jpg": ("image/jpeg", "JPEG"),
    ".jpeg": ("image/jpeg", "JPEG"),
    ".png": ("image/png", "PNG"),
}
PDF_TYPE = {".pdf": ("application/pdf", "PDF")}


class ApiError(HTTPException):
    """Structured application error with a safe public message."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(status_code, detail={"code": code, "message": message})


def too_large() -> ApiError:
    """Return the shared error for HTTP body and stored file limits."""
    return ApiError(
        413, "upload_too_large", "The request exceeds the configured limit."
    )


class BodyLimit:
    """Bound consumed request bytes, including chunked and multipart bodies."""

    def __init__(self, app: ASGIApp, *, file_limit: int) -> None:
        self.app = app
        self.multipart_limit = file_limit + 65_536

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        content_type = headers.get("content-type", "").split(";", 1)[0].lower()
        limit = (
            self.multipart_limit if content_type == "multipart/form-data" else 65_536
        )
        declared = headers.get("content-length")
        if declared is not None and (
            not declared.isascii() or not declared.isdecimal() or len(declared) > 12
        ):
            error = ApiError(400, "invalid_length", "Invalid Content-Length.")
            await JSONResponse({"detail": error.detail}, error.status_code)(
                scope, receive, send
            )
            return
        if declared is not None and int(declared) > limit:
            error = too_large()
            await JSONResponse({"detail": error.detail}, error.status_code)(
                scope, receive, send
            )
            return
        size = 0

        async def limited_receive() -> Message:
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > limit:
                raise too_large()
            return message

        await self.app(scope, limited_receive, send)


def save_upload(
    upload: UploadFile,
    directory: Path,
    max_bytes: int,
    allowed: dict[str, tuple[str, str]],
) -> tuple[Path, str]:
    """Validate the display basename and copy a size-bounded file with its hash."""
    name = unicodedata.normalize("NFC", upload.filename or "")
    if (
        not 1 <= len(name) <= 200
        or len(name.encode("utf-8", errors="replace")) > 240
        or name != name.strip().rstrip(".")
        or any(char in name for char in '\\/<>:"|?*')
        or any(unicodedata.category(char).startswith("C") for char in name)
        or PureWindowsPath(name).is_reserved()
    ):
        raise ApiError(422, "invalid_filename", "Provide a safe filename.")
    format_info = allowed.get(Path(name).suffix.lower())
    if format_info is None or upload.content_type not in (
        None,
        "",
        "application/octet-stream",
        format_info[0],
    ):
        raise ApiError(415, "unsupported_file_type", "Unsupported file type.")
    if upload.size is not None and upload.size > max_bytes:
        raise too_large()

    target = directory / name
    digest = hashlib.sha256()
    size = 0
    with target.open("xb") as output:
        while chunk := upload.file.read(65_536):
            size += len(chunk)
            if size > max_bytes:
                raise too_large()
            digest.update(chunk)
            output.write(chunk)
    if not size:
        raise ApiError(422, "empty_file", "The uploaded file is empty.")
    return target, digest.hexdigest()


def validate_image(path: Path, max_pixels: int) -> None:
    """Verify the decoded image type, frame count, dimensions, and pixel data."""
    try:
        expected_format = IMAGE_TYPES[path.suffix.lower()][1]
        with Image.open(path, formats=[expected_format]) as image:
            if image.width * image.height > max_pixels:
                raise too_large()
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Multiple image frames")
            image.verify()
        with Image.open(path, formats=[expected_format]) as image:
            image.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise too_large() from error
    except (OSError, SyntaxError, ValueError) as error:
        raise ApiError(
            422, "invalid_image", "Upload a valid JPEG or PNG image."
        ) from error
