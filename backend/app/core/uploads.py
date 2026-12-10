"""
app/core/uploads.py
===================
Streaming upload helpers with hard size caps and magic-byte validation.
"""

from __future__ import annotations

from fastapi import HTTPException, UploadFile

MAX_RESUME_BYTES: int = 15 * 1024 * 1024   # 15 MB
MAX_VIDEO_BYTES: int = 50 * 1024 * 1024    # 50 MB
ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".webm", ".mp4", ".mov"})
_CHUNK_BYTES: int = 1024 * 1024            # 1 MB


async def read_upload_with_limit(
    upload: UploadFile,
    max_bytes: int,
    check_pdf_magic: bool = True,
) -> bytes:
    """
    Read an UploadFile in 1 MB chunks, enforcing `max_bytes` before buffering
    excessive payloads in memory. Optionally verifies `%PDF-` header for `.pdf`.
    """
    chunks: list[bytes] = []
    total = 0

    while True:
        chunk = await upload.read(_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail="Uploaded file exceeds size limit",
            )
        chunks.append(chunk)

    data = b"".join(chunks)
    if check_pdf_magic:
        fname = (upload.filename or "").strip().lower()
        ctype = (upload.content_type or "").strip().lower()
        if fname.endswith(".pdf") or ctype == "application/pdf":
            if data and not data.lstrip().startswith(b"%PDF-"):
                raise HTTPException(
                    status_code=400,
                    detail="Invalid PDF file: missing %PDF- header.",
                )
    return data
