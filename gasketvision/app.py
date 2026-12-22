"""FastAPI app: data collection, phone camera, and live gasket identification + stack counting.

Run:  python scripts/run_server.py      then open http://127.0.0.1:8000
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from . import __version__, camera, config, counter, db, identifier, services


@asynccontextmanager
async def lifespan(_app):
    config.ensure_dirs()
    db.init_db()
    with db.session() as c:
        counter.ensure_results_columns(c)
    yield
    camera.reset()          # release the USB webcam on shutdown


app = FastAPI(title="GasketVision", version=__version__, lifespan=lifespan)
STATIC = Path(__file__).parent / "static"
NO_CACHE = {"Cache-Control": "no-store"}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


# ---------- gasket types (the manual dropdown) ----------
class SpecIn(BaseModel):
    category: str
    description: Optional[str] = ""
    material: Optional[str] = ""
    outer_diam_mm: Optional[float] = None
    inner_diam_mm: Optional[float] = None
    thickness_mm: float
    reference_qty: Optional[int] = None
    part_no: Optional[str] = None
    customer: Optional[str] = None
    thickness_tol_mm: Optional[float] = None
    shape: Optional[str] = None
    needs_verify: Optional[bool] = False
    notes: Optional[str] = None


@app.get("/api/specs")
def list_specs(active_only: bool = False):
    """Gasket catalogue, with how many photos each type already has."""
    where = "WHERE p.active = 1" if active_only else ""
    with db.session() as c:
        return [dict(r) for r in c.execute(
            f"""SELECT p.*, (SELECT COUNT(*) FROM images i JOIN stacks s USING(stack_id)
                            WHERE s.category=p.category AND s.source='real') AS n_photos
               FROM specs p {where} ORDER BY p.active DESC, p.material, p.category""")]


@app.post("/api/specs")
def save_spec(s: SpecIn):
    try:
        with db.session() as c:
            services.upsert_spec(c, s.category, s.description, s.material, s.outer_diam_mm,
                                 s.inner_diam_mm, s.thickness_mm, s.reference_qty,
                                 part_no=s.part_no, customer=s.customer, thickness_tol=s.thickness_tol_mm,
                                 shape=s.shape, needs_verify=s.needs_verify, notes=s.notes)
    except services.ValidationError as e:
        raise HTTPException(422, str(e))
    return {"ok": True}


@app.post("/api/specs/reload_catalogue")
def reload_catalogue():
    """Re-read catalogue/gaskets.csv (after you edit it) and remove unused placeholder types."""
    try:
        with db.session() as c:
            return services.load_catalogue(c, drop_unused=True)
    except services.ValidationError as e:
        raise HTTPException(422, str(e))


# ---------- live identification + stack counting (Parts 3 & 4) ----------
@app.get("/api/model/status")
def get_model_status():
    id_stat = identifier.model_status()
    cnt_stat = counter.counter_status()
    return {**id_stat, "counter": cnt_stat}


@app.post("/api/predict")
async def predict_image(
    file: UploadFile = File(...),
    roi: str = Form(""),
    log_result: bool = Form(True),
):
    data = await file.read()
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(413, "Image larger than 25 MB.")
    try:
        parsed_roi = identifier.parse_roi(roi)
        with db.session() as c:
            counter.ensure_results_columns(c)
            res = counter.inspect_bytes(data, roi=parsed_roi, conn=c)
            if log_result:
                reasons = [x for x in (res.get("flag_reason"), res.get("count_flag_reason")) if x]
                combined_flag = "; ".join(reasons) if reasons else None
                cur = c.execute(
                    """INSERT INTO results
                       (image_path, category_source, pred_category, category_conf,
                        pred_count, count_conf, flag_reason, needs_review, status,
                        latency_ms, model_version, created_at)
                       VALUES (?, 'auto', ?, ?, ?, ?, ?, ?, 'auto_estimated', ?, ?, ?)""",
                    (
                        file.filename or "demo_upload.jpg",
                        res["pred_category"],
                        res["confidence"],
                        res["pred_count"],
                        res["count_confidence"],
                        combined_flag,
                        res["needs_review"],
                        res["total_latency_ms"],
                        res["model_version"],
                        db.now(),
                    ),
                )
                res["result_id"] = cur.lastrowid
        return res
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))


class VerifyIn(BaseModel):
    final_category: Optional[str] = None
    final_count: Optional[int] = None


@app.post("/api/results/{result_id}/verify")
def verify_result(result_id: int, body: VerifyIn):
    with db.session() as c:
        counter.ensure_results_columns(c)
        row = c.execute(
            "SELECT result_id, pred_category, pred_count FROM results WHERE result_id=?",
            (result_id,),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Result not found")
        cat = (body.final_category or row["pred_category"] or "").strip().upper()
        cnt = body.final_count if body.final_count is not None else row["pred_count"]
        c.execute(
            """UPDATE results
               SET final_category = ?, final_count = ?, status = 'manually_verified', needs_review = 0
               WHERE result_id = ?""",
            (cat, cnt, result_id),
        )
    return {"ok": True, "result_id": result_id, "final_category": cat, "final_count": cnt}


# ---------- data collection ----------
@app.get("/api/next_stack_id")
def next_stack_id(category: str, single: bool = False):
    with db.session() as c:
        return {"stack_id": services.suggest_sample_id(c, category, single)}


@app.post("/api/capture")
async def capture(file: UploadFile = File(...), category: str = Form(...), true_count: int = Form(...),
                  stack_id: str = Form(...), session_id: str = Form(...), notes: str = Form(""),
                  roi: str = Form(""), force: bool = Form(False)):
    data = await file.read()
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(413, "Image larger than 25 MB.")
    try:
        with db.session() as c:
            return services.save_capture(c, data=data, filename=file.filename or "", category=category,
                                         true_count=true_count, stack_id=stack_id, session_id=session_id,
                                         notes=notes, roi=roi, force=force)
    except services.ValidationError as e:
        raise HTTPException(422, str(e))


@app.get("/api/session_progress")
def session_progress(session_id: str):
    with db.session() as c:
        return services.session_progress(c, session_id)


@app.get("/api/dataset/summary")
def dataset_summary():
    with db.session() as c:
        return services.dataset_summary(c)


@app.get("/api/stacks/{stack_id}/images")
def stack_images(stack_id: str):
    with db.session() as c:
        rows = c.execute("SELECT image_id, quality_ok, created_at FROM images WHERE stack_id=? ORDER BY image_id",
                         (stack_id,)).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/images/{image_id}/file")
def image_file(image_id: int):
    with db.session() as c:
        r = c.execute("SELECT path FROM images WHERE image_id=?", (image_id,)).fetchone()
    if not r:
        raise HTTPException(404, "No such image")
    p = (config.ROOT / r["path"]).resolve()
    if config.ROOT.resolve() not in p.parents or not p.is_file():
        raise HTTPException(404, "File missing")
    return FileResponse(p)


# ---------- phone camera (server-side, so it works with a phone on USB) ----------
class CameraSettingsIn(BaseModel):
    mode: Optional[str] = None
    url: Optional[str] = None
    photo_path: Optional[str] = None
    device_index: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None


@app.get("/api/camera/settings")
def camera_settings():
    return camera.load_settings()


@app.post("/api/camera/settings")
def camera_save_settings(s: CameraSettingsIn):
    try:
        return camera.save_settings({k: v for k, v in (s.model_dump() if hasattr(s, 'model_dump') else s.dict()).items() if v is not None})
    except (camera.CameraError, ValueError) as e:
        raise HTTPException(422, str(e))


@app.post("/api/camera/connect")
def camera_connect():
    """adb forward (if needed) + one test photo. Always 200; read 'ok' and 'message'."""
    return camera.connect()


@app.get("/api/camera/devices")
def camera_devices():
    return camera.list_devices()


@app.get("/api/camera/preview.jpg")
def camera_preview():
    try:
        return Response(camera.get_camera().preview_jpeg(), media_type="image/jpeg", headers=NO_CACHE)
    except camera.CameraError as e:
        raise HTTPException(503, str(e))


@app.post("/api/camera/snapshot")
def camera_snapshot():
    """Full-resolution photo from the phone. The browser then shows it for ROI + labelling."""
    try:
        return Response(camera.get_camera().snapshot(), media_type="image/jpeg", headers=NO_CACHE)
    except camera.CameraError as e:
        raise HTTPException(503, str(e))