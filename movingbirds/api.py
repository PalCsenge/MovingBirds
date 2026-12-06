from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse

from movingbirds import __version__, config

app = FastAPI(
    title="Moving Birds",
    description="Fehér gólyák repülése valódi 2014-es GPS-adatokból tanult modellel",
    version=__version__,
)
app.state.cache_dir = config.CACHE_DIR

MODEL_DETAILS = f"{config.ML_DIRECTORY}/flight_model.json"
HINTS = {
    config.JOURNEY_CACHE_FILE: "Nincs vándorlási jelenet – futtasd: python -m movingbirds train-flock, majd journey",
    MODEL_DETAILS: "Nincs repülési modell – futtasd: python -m movingbirds train-flock",
}


def cached_file(request, name):
    path = request.app.state.cache_dir / name
    if not path.exists():
        raise HTTPException(status_code=404, detail=HINTS[name])
    return FileResponse(path, media_type="application/json")


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/api/journey")
def journey(request: Request):
    return cached_file(request, config.JOURNEY_CACHE_FILE)


@app.get("/api/model")
def model(request: Request):
    return cached_file(request, MODEL_DETAILS)
