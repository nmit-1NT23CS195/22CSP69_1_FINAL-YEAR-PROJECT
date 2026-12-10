from fastapi import APIRouter, File, HTTPException, UploadFile
from app.core.uploads import MAX_RESUME_BYTES, read_upload_with_limit
from app.services.resume_service import extract_text
from app.api.schemas import ResumeUploadResponse

router = APIRouter()


@router.post("/upload", response_model=ResumeUploadResponse)
async def upload_resume(file: UploadFile = File(...)):
    file_bytes = await read_upload_with_limit(file, MAX_RESUME_BYTES, check_pdf_magic=True)
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded resume file is empty.")
    text = extract_text(file_bytes, file.filename or "")
    return ResumeUploadResponse(resume_text=text)
