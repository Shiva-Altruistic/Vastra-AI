import json
import shutil
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path("/mnt/c/Users/karet/sam3d-project")

SAM_REPO = PROJECT_ROOT / "sam-3d-body"
SAM_DEMO = SAM_REPO / "demo.py"

CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints/sam-3d-body-dinov3/model.ckpt"
)

MHR_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
)

JOB_ROOT = PROJECT_ROOT / "reconstruction-api/outputs/jobs"

MEASUREMENT_API_URL = "http://127.0.0.1:8000"

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_IMAGE_DIMENSION = 12000
SAM_TIMEOUT_SECONDS = 1800

JOB_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Unified SAM 3D Reconstruction API",
    description="Photo-to-avatar and body measurement orchestration service",
    version="1.0.0",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# JOB STORAGE
# --------------------------------------------------

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save_job(job_dir: Path, data: dict):
    job_file = job_dir / "job.json"
    temporary_file = job_dir / "job.tmp"

    temporary_file.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )

    temporary_file.replace(job_file)


def read_job(job_id: str):
    job_dir = JOB_ROOT / job_id
    job_file = job_dir / "job.json"

    if not job_file.exists():
        raise HTTPException(status_code=404, detail="Job not found")

    return json.loads(job_file.read_text(encoding="utf-8"))


# --------------------------------------------------
# RECONSTRUCTION WORKER
# --------------------------------------------------

def process_reconstruction(job_id: str):
    job_dir = JOB_ROOT / job_id
    input_dir = job_dir / "input"
    output_dir = job_dir / "sam_output"

    job = read_job(job_id)

    try:
        job["status"] = "reconstructing"
        job["updated_at"] = utc_now()
        save_job(job_dir, job)

        # Run the existing SAM 3D demo.
        command = [
            str(PROJECT_ROOT / ".venv-linux/bin/python"),
            str(SAM_DEMO),
            "--image_folder", str(input_dir),
            "--output_folder", str(output_dir),
            "--checkpoint_path", str(CHECKPOINT),
            "--mhr_path", str(MHR_CHECKPOINT),
            "--fov_name", "",
        ]

        result = subprocess.run(
            command,
            cwd=str(SAM_REPO),
            capture_output=True,
            text=True,
            timeout=SAM_TIMEOUT_SECONDS,
        )

        (job_dir / "sam_stdout.log").write_text(
            result.stdout or "",
            encoding="utf-8",
        )

        (job_dir / "sam_stderr.log").write_text(
            result.stderr or "",
            encoding="utf-8",
        )

        if result.returncode != 0:
            raise RuntimeError(
                "SAM 3D reconstruction failed. "
                "Check sam_stderr.log for details."
            )

        # Locate generated assets.
        npz_files = sorted(output_dir.glob("*_person_*.npz"))

        if not npz_files:
            raise RuntimeError(
                "SAM 3D completed but did not generate a person NPZ file."
            )

        # Initial MVP: use the first detected person.
        npz_file = npz_files[0]
        asset_prefix = npz_file.with_suffix("")

        obj_file = asset_prefix.with_suffix(".obj")
        glb_file = asset_prefix.with_suffix(".glb")

        if not obj_file.exists() or not glb_file.exists():
            raise RuntimeError("SAM 3D did not generate all expected assets.")

        job["status"] = "measuring"
        job["updated_at"] = utc_now()
        job["assets"] = {
            "npz": str(npz_file.relative_to(job_dir)),
            "obj": str(obj_file.relative_to(job_dir)),
            "glb": str(glb_file.relative_to(job_dir)),
        }
        save_job(job_dir, job)

        # Submit the generated NPZ to the existing measurement API.
        with npz_file.open("rb") as npz_stream:
            response = httpx.post(
                f"{MEASUREMENT_API_URL}/measure",
                files={
                    "file": (
                        npz_file.name,
                        npz_stream,
                        "application/octet-stream",
                    )
                },
                data={
                    "height_cm": str(job["height_cm"]),
                    "height_verified": "false",
                    "height_source": "user_supplied_reference_pending_verification",
                },
                timeout=600,
            )

        response.raise_for_status()
        measurement_result = response.json()

        (job_dir / "measurement_response.json").write_text(
            json.dumps(measurement_result, indent=2),
            encoding="utf-8",
        )

        job["status"] = "completed"
        job["updated_at"] = utc_now()
        job["measurement_job_id"] = measurement_result.get("job_id")
        job["measurement_result"] = measurement_result

        save_job(job_dir, job)

    except Exception as exc:
        job = read_job(job_id)
        job["status"] = "failed"
        job["updated_at"] = utc_now()
        job["error"] = str(exc)
        save_job(job_dir, job)


# --------------------------------------------------
# API ENDPOINTS
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "unified-reconstruction-api",
        "sam_demo_available": SAM_DEMO.exists(),
        "sam_checkpoint_available": CHECKPOINT.exists(),
        "mhr_checkpoint_available": MHR_CHECKPOINT.exists(),
    }


@app.post("/reconstruct", status_code=202)
async def reconstruct(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    height_cm: float = Form(...),
):
    if not 50 <= height_cm <= 250:
        raise HTTPException(
            status_code=400,
            detail="height_cm must be between 50 and 250",
        )

    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    extension = Path(file.filename).suffix.lower()

    if extension not in {".jpg", ".jpeg", ".png"}:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are supported",
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 25 MB upload limit",
        )

    try:
        from io import BytesIO

        with Image.open(BytesIO(contents)) as image:
            image.verify()

        with Image.open(BytesIO(contents)) as image:
            width, height = image.size
            image_format = image.format

        if image_format not in {"JPEG", "PNG"}:
            raise HTTPException(
                status_code=400,
                detail="Image content must be JPEG or PNG",
            )

        if max(width, height) > MAX_IMAGE_DIMENSION:
            raise HTTPException(
                status_code=400,
                detail="Image dimensions exceed the allowed limit",
            )

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image",
        )

    if not SAM_DEMO.exists() or not CHECKPOINT.exists() or not MHR_CHECKPOINT.exists():
        raise HTTPException(
            status_code=500,
            detail="SAM 3D demo or model checkpoint is missing",
        )

    job_id = str(uuid.uuid4())
    job_dir = JOB_ROOT / job_id
    input_dir = job_dir / "input"

    input_dir.mkdir(parents=True)
    (job_dir / "sam_output").mkdir()

    image_name = "person" + extension
    image_path = input_dir / image_name
    image_path.write_bytes(contents)

    job = {
        "job_id": job_id,
        "status": "queued",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "original_filename": file.filename,
        "image_dimensions": {
            "width": width,
            "height": height,
        },
        "height_cm": height_cm,
        "height_verified": False,
        "assets": {},
        "measurement_job_id": None,
        "measurement_result": None,
        "error": None,
    }

    save_job(job_dir, job)

    background_tasks.add_task(process_reconstruction, job_id)

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Photo accepted. Reconstruction has been queued.",
        "status_url": f"/jobs/{job_id}",
    }


@app.get("/jobs/{job_id}")
def get_reconstruction_job(job_id: str):
    return read_job(job_id)


@app.get("/jobs/{job_id}/assets/{asset_name}")
def get_job_asset(job_id: str, asset_name: str):
    job = read_job(job_id)

    allowed_assets = {
        "npz": job.get("assets", {}).get("npz"),
        "obj": job.get("assets", {}).get("obj"),
        "glb": job.get("assets", {}).get("glb"),
    }

    if asset_name not in allowed_assets or not allowed_assets[asset_name]:
        raise HTTPException(status_code=404, detail="Asset not available")

    asset_path = (JOB_ROOT / job_id / allowed_assets[asset_name]).resolve()
    job_path = (JOB_ROOT / job_id).resolve()

    if job_path not in asset_path.parents or not asset_path.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")

    from fastapi.responses import FileResponse

    return FileResponse(asset_path, filename=asset_path.name)
