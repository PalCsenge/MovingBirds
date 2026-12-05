from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse

from movingbirds import __version__, config

app = FastAPI(
    title="Moving Birds",
    description="A fehér gólya (Ciconia ciconia) vándorlásának gépi tanulásos előrejelzése",
    version=__version__,
)
app.state.cache_dir = config.CACHE_DIR

HINTS = {
    config.PREDICTION_CACHE_FILE: "Nincs jóslat – futtasd: python -m movingbirds train, majd predict",
    config.FLIGHT_CACHE_FILE: "Nincs valós léptékű repülés – futtasd: python -m movingbirds train-flock, majd fly",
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


@app.get("/api/prediction")
def prediction(request: Request):
    return cached_file(request, config.PREDICTION_CACHE_FILE)


@app.get("/api/flight")
def flight(request: Request):
    return cached_file(request, config.FLIGHT_CACHE_FILE)
