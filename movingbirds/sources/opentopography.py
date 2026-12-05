import math

from movingbirds.config import HTTP_TIMEOUT_SECONDS, OPENTOPOGRAPHY_GLOBALDEM_API

DEM_TYPE = "COP90"

MAX_AREA_KM2 = 100_000


def bbox_area_km2(bbox):
    lat_km = (bbox.north - bbox.south) * 111.32
    lon_km = (bbox.east - bbox.west) * 111.32 * math.cos(math.radians(bbox.center[0]))
    return lat_km * lon_km


def download_dem(session, bbox, api_key, path):
    response = session.get(
        OPENTOPOGRAPHY_GLOBALDEM_API,
        params={
            "demtype": DEM_TYPE,
            "south": bbox.south, "north": bbox.north,
            "west": bbox.west, "east": bbox.east,
            "outputFormat": "GTiff",
            "API_Key": api_key,
        },
        timeout=HTTP_TIMEOUT_SECONDS * 5,
        stream=True,
    )
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "")
    if "tif" not in content_type and "octet-stream" not in content_type:
        raise RuntimeError(f"OpenTopography hiba: {response.text[:300]}")
    tmp = path.with_suffix(".part")
    with open(tmp, "wb") as file:
        for chunk in response.iter_content(chunk_size=1 << 20):
            file.write(chunk)
    tmp.replace(path)
    return path
