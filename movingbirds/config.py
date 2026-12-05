import os
from pathlib import Path

SPECIES_SCIENTIFIC_NAME = "Ciconia ciconia"
SPECIES_COMMON_NAME = "Fehér gólya"

MIGRATORY_DIVIDE_LONGITUDE = 10.5
WESTERN_FLYWAY = (
    ("Gibraltári-szoros", 36.0, -5.6),
    ("Marokkó déli része", 30.0, -8.0),
)
EASTERN_FLYWAY = (
    ("Boszporusz", 41.1, 29.0),
    ("Iskenderuni-öböl", 36.6, 36.2),
    ("Szuezi-szoros", 30.0, 32.5),
)

OPEN_METEO_ARCHIVE_API = "https://archive-api.open-meteo.com/v1/archive"
OPENTOPOGRAPHY_GLOBALDEM_API = "https://portal.opentopography.org/API/globaldem"

USER_AGENT = "MovingBirds/0.1 (white stork migration simulator, educational project)"
HTTP_TIMEOUT_SECONDS = 60

OPENTOPOGRAPHY_API_KEY = os.environ.get("OPENTOPOGRAPHY_API_KEY")

CACHE_DIR = Path(os.environ.get("MOVINGBIRDS_CACHE_DIR", Path.cwd() / "cache"))
PREDICTION_CACHE_FILE = "prediction_cache.json"
FLIGHT_CACHE_FILE = "flight_cache.json"
JOURNEY_CACHE_FILE = "journey_cache.json"
ML_DIRECTORY = "ml"
TILE_DIRECTORY = "tiles"
