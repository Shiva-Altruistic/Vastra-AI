from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4, UUID
import sys
import json
import math
import logging
import dataclasses
import shutil

import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from starlette.concurrency import run_in_threadpool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENGINE_SRC = PROJECT_ROOT / "body-measurement-engine" / "src"
JOBS_ROOT = PROJECT_ROOT / "body-measurement-engine" / "outputs" / "api_jobs"

sys.path.insert(0, str(ENGINE_SRC))

from measurement_engine.run import run_engine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_UPLOAD_SIZE = 25 * 1024 * 1024

JOBS_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="AI Body Measurement API",
    description="Persistent SAM 3D Body Measurement Service",
    version="0.3.0",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_safe(value):
    """Convert NumPy and other supported values into JSON-safe values."""
    if dataclasses.is_dataclass(value):
        return json_safe(dataclasses.asdict(value))

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def write_json_atomic(path: Path, data: dict):
    """Write JSON through a temporary file to avoid partial metadata."""
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(json_safe(data), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temp_path.replace(path)


def get_job_directory(job_id: str) -> Path:
    """Validate the job ID before resolving its directory."""
    try:
        UUID(job_id)
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(status_code=400, detail="Invalid job ID.")

    job_dir = JOBS_ROOT / job_id

    if not job_dir.is_dir():
        raise HTTPException(status_code=404, detail="Job not found.")

    return job_dir


def read_job_metadata(job_dir: Path):
    metadata_path = job_dir / "job.json"

    if not metadata_path.is_file():
        raise HTTPException(
            status_code=500,
            detail="Job metadata is missing or corrupted.",
        )

    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        raise HTTPException(
            status_code=500,
            detail="Unable to read job metadata.",
        )


@app.get("/")
def root():
    return {
        "service": "AI Body Measurement API",
        "status": "running",
        "version": "0.3.0",
        "documentation": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "measurement_engine": "configured",
        "persistent_storage": "configured",
    }


@app.post("/measure")
async def measure_body(
    file: UploadFile = File(...),
    height_cm: float = Form(...),
    height_verified: bool = Form(False),
    height_source: str | None = Form(None),
):
    if not file.filename or not file.filename.lower().endswith(".npz"):
        raise HTTPException(
            status_code=400,
            detail="Upload a valid SAM 3D .npz reconstruction file.",
        )

    if not math.isfinite(height_cm) or not 50 <= height_cm <= 250:
        raise HTTPException(
            status_code=400,
            detail="Height must be between 50 and 250 cm.",
        )

    if height_verified and not height_source:
        raise HTTPException(
            status_code=400,
            detail="height_source is required when height_verified is true.",
        )

    contents = await file.read(MAX_UPLOAD_SIZE + 1)

    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Upload exceeds the 25 MB limit.",
        )

    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    job_id = str(uuid4())
    job_dir = JOBS_ROOT / job_id
    output_dir = job_dir / "output"
    input_path = job_dir / "input.npz"
    report_path = job_dir / "report.json"

    try:
        job_dir.mkdir(parents=True, exist_ok=False)
        output_dir.mkdir(parents=True, exist_ok=True)
        input_path.write_bytes(contents)

        metadata = {
            "job_id": job_id,
            "status": "processing",
            "created_at_utc": utc_now(),
            "completed_at_utc": None,
            "filename": Path(file.filename).name,
            "height_cm": height_cm,
            "height_verified": height_verified,
            "height_source": height_source,
            "error": None,
        }
        write_json_atomic(job_dir / "job.json", metadata)

        report = await run_in_threadpool(
            run_engine,
            input_path=str(input_path),
            height_cm=height_cm,
            output_dir=str(output_dir),
            height_verified=height_verified,
            height_source=height_source,
        )

        safe_report = json_safe(report)
        write_json_atomic(report_path, safe_report)

        metadata["status"] = "completed"
        metadata["completed_at_utc"] = utc_now()
        write_json_atomic(job_dir / "job.json", metadata)

        return {
            "status": "success",
            "job_id": job_id,
            "filename": metadata["filename"],
            "height_cm": height_cm,
            "report_url": f"/jobs/{job_id}",
            "status_url": f"/jobs/{job_id}/status",
            "measurements": safe_report,
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Measurement job %s failed", job_id)

        if job_dir.exists():
            metadata_path = job_dir / "job.json"
            try:
                metadata = (
                    json.loads(metadata_path.read_text(encoding="utf-8"))
                    if metadata_path.exists()
                    else {"job_id": job_id, "created_at_utc": utc_now()}
                )
                metadata["status"] = "failed"
                metadata["completed_at_utc"] = utc_now()
                metadata["error"] = (
                    "Measurement pipeline failed. Check server logs."
                )
                write_json_atomic(metadata_path, metadata)
            except Exception:
                logger.exception(
                    "Could not save failure metadata for %s", job_id
                )

        raise HTTPException(
            status_code=500,
            detail={
                "message": "Measurement pipeline failed. Check server logs.",
                "job_id": job_id,
            },
        )

    finally:
        await file.close()


@app.get("/jobs/{job_id}/status")
def get_job_status(job_id: str):
    job_dir = get_job_directory(job_id)
    metadata = read_job_metadata(job_dir)

    return {
        "job_id": job_id,
        "status": metadata.get("status"),
        "created_at_utc": metadata.get("created_at_utc"),
        "completed_at_utc": metadata.get("completed_at_utc"),
        "error": metadata.get("error"),
    }


@app.get("/jobs/{job_id}")
def get_job_report(job_id: str):
    job_dir = get_job_directory(job_id)
    metadata = read_job_metadata(job_dir)

    if metadata.get("status") != "completed":
        raise HTTPException(
            status_code=409,
            detail=(
                "Job is not complete. "
                f"Current status: {metadata.get('status')}"
            ),
        )

    report_path = job_dir / "report.json"

    if not report_path.is_file():
        raise HTTPException(status_code=404, detail="Saved report not found.")

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        raise HTTPException(status_code=500, detail="Saved report is corrupted.")

    return {
        "status": "success",
        "job_id": job_id,
        "filename": metadata.get("filename"),
        "height_cm": metadata.get("height_cm"),
        "measurements": report,
    }


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str):
    job_dir = get_job_directory(job_id)
    shutil.rmtree(job_dir)

    return {
        "status": "deleted",
        "job_id": job_id,
        "message": "Job files and reports have been deleted.",
    }
