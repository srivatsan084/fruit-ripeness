from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn, shutil, os

try:
    from ml_models import load_models, classify, detect_fruit, get_model_info
    from shelf_life import calculate_shelf_life
    from schemas import HealthResponse, HistoryRecord, PredictResponse
    from config import UPLOAD_DIR, settings
except ImportError:
    from .ml_models import load_models, classify, detect_fruit, get_model_info
    from .shelf_life import calculate_shelf_life
    from .schemas import HealthResponse, HistoryRecord, PredictResponse
    from .config import UPLOAD_DIR, settings

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield


app = FastAPI(title=settings.APP_NAME, version=settings.APP_VERSION, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
        "http://0.0.0.0:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(...),
    temperature: float = Form(...),
    humidity: float = Form(...),
    storage_type: str = Form(...)  # "fridge", "room_temp", "freezer"
):
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(400, "Only JPG/PNG images allowed")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    safe_filename = os.path.basename(file.filename or "upload.jpg")
    upload_path = os.path.join(UPLOAD_DIR, safe_filename)

    with open(upload_path, "wb") as buffer:
        file.file.seek(0)
        shutil.copyfileobj(file.file, buffer)

    with open(upload_path, "rb") as saved_file:
        img = saved_file.read()

    fruit_type = detect_fruit(img)
    freshness, confidence = classify(img)

    normalized_storage_type = "room_temp" if storage_type == "room" else storage_type
    conditions = {"temp": temperature, "humidity": humidity, "type": normalized_storage_type}
    days_left = calculate_shelf_life(fruit_type, freshness, conditions)

    return PredictResponse(
        fruit=fruit_type,
        status=freshness,
        confidence=round(confidence, 2),
        days_left=days_left,
        recommendation=""
    )


@app.get("/history", response_model=list[HistoryRecord])
async def history() -> list[HistoryRecord]:
    # query your DB here and return list of past results
    return []


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    try:
        get_model_info()
        return HealthResponse(status="ok", models_loaded=True)
    except RuntimeError:
        return HealthResponse(status="degraded", models_loaded=False)


@app.exception_handler(Exception)
async def global_handler(request, exc):
    return JSONResponse(status_code=500, content={"error": str(exc)})


if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
