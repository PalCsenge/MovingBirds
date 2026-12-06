import hashlib
import zipfile
from pathlib import Path

import pandas as pd

from movingbirds.config import HTTP_TIMEOUT_SECONDS

REPOSITORY_BITSTREAM = "https://datarepository.movebank.org/server/api/core/bitstreams/{uuid}/content"

REPOSITORY_DATASETS = {
    "flock-2014": {
        "title": "Fall migration of white storks in 2014 (1 Hz GPS, 60 jeladós fiatal gólya)",
        "gps_bitstream": "b4178d75-0023-4611-9394-c65cd74458ae",
        "file": "fall-migration-white-storks-2014-gps.csv.zip",
        "bytes": 232976084,
        "md5": "c1fa0c4ca28d3fce5d61caaac36e87d2",
        "citation": "Weinzierl R, Bohrer G, Kranstauber B, Fiedler W, Schaefle W, Wikelski M, Flack A (2017) "
                    "Data from: Wind estimation based on thermal soaring of birds. Movebank Data Repository. "
                    "doi:10.5441/001/1.bj96m274",
        "license": "CC0 1.0",
        "purpose": "flock",
    },
    "sw-germany": {
        "title": "LifeTrack White Stork SW Germany (2013–2023, 92 jeladós gólya)",
        "gps_bitstream": "c5d28936-51ce-455c-8827-a0a8027501d8",
        "file": "lifetrack-sw-germany-gps.csv.zip",
        "bytes": 477727837,
        "md5": "c89e97548d94e5b7eec24b1d6bd92ac1",
        "citation": "Fiedler W, Flack A, Schäfle W, Keeves B, Quetting M, Eid B, Schmid H, Wikelski M (2024) "
                    "Data from: Study \"LifeTrack White Stork SW Germany\" (2013-2023). Movebank Data Repository. "
                    "doi:10.5441/001/1.ck04mn78_2",
        "license": "CC0 1.0",
        "purpose": "migration",
    },
    "bavaria": {
        "title": "LifeTrack White Stork Bavaria (2014–2023, 67 jeladós gólya)",
        "gps_bitstream": "f308f190-7496-413d-9771-2c79f5e5eb35",
        "file": "lifetrack-bavaria-gps.csv.zip",
        "bytes": 196267588,
        "md5": "45adf2ec7b0d89e168ae39c02d8fd655",
        "citation": "Fiedler W, Leppelsack E, Leppelsack H, Stahl T, Wieding O, Wikelski M (2024) "
                    "Data from: Study \"LifeTrack White Stork Bavaria\" (2014-2023). Movebank Data Repository. "
                    "doi:10.5441/001/1.v1cs4nn0_2",
        "license": "CC0 1.0",
        "purpose": "migration",
    },
    "oberschwaben": {
        "title": "LifeTrack White Stork Oberschwaben (2014–2023, 18 jeladós gólya)",
        "gps_bitstream": "5993caae-5745-49d9-875f-90cfa861f34f",
        "file": "lifetrack-oberschwaben-gps.csv.zip",
        "bytes": 92979383,
        "md5": "a6fecd5bb495695f384bf5f2ea537589",
        "citation": "Fiedler W, Flack A, Schmid A, Reinhard U, Wikelski M (2024) "
                    "Data from: Study \"LifeTrack White Stork Oberschwaben\" (2014-2023). Movebank Data Repository. "
                    "doi:10.5441/001/1.c42j3js7_2",
        "license": "CC0 1.0",
        "purpose": "migration",
    },
}
MIGRATION_DATASETS = tuple(name for name, dataset in REPOSITORY_DATASETS.items() if dataset["purpose"] == "migration")
FLOCK_DATASET = "flock-2014"
OUTLIER_FLAGS = ("algorithm_marked_outlier", "import_marked_outlier", "manually_marked_outlier")

COLUMNS = {
    "individual_local_identifier": "individual",
    "timestamp": "timestamp",
    "location_lat": "latitude",
    "location_long": "longitude",
    "height_above_ellipsoid": "height_m",
}


def file_md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_repository_dataset(session, name, cache_dir):
    dataset = REPOSITORY_DATASETS[name]
    path = Path(cache_dir) / "movebank" / dataset["file"]
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    done = tmp.stat().st_size if tmp.exists() else 0
    response = session.get(REPOSITORY_BITSTREAM.format(uuid=dataset["gps_bitstream"]),
                           headers={"Range": f"bytes={done}-"} if done else {},
                           timeout=HTTP_TIMEOUT_SECONDS * 10, stream=True)
    if not (done and response.status_code == 416):
        response.raise_for_status()
        with open(tmp, "ab" if done and response.status_code == 206 else "wb") as file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                file.write(chunk)
    if dataset.get("md5") and file_md5(tmp) != dataset["md5"]:
        tmp.unlink()
        raise ValueError(f"Sérült letöltés ({name}): az ellenőrzőösszeg nem egyezik, futtasd újra a parancsot")
    tmp.replace(path)
    return path


def _largest_csv(archive):
    candidates = [i for i in archive.infolist() if i.filename.endswith(".csv") and "__MACOSX" not in i.filename]
    return max(candidates, key=lambda info: info.file_size).filename


def read_tracks(source):
    source = Path(source)
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as archive:
            with archive.open(_largest_csv(archive)) as file:
                return normalize(pd.read_csv(file, usecols=_wanted_columns, low_memory=False))
    return normalize(pd.read_csv(source, usecols=_wanted_columns, low_memory=False))


def iter_fixes(source, chunksize=500_000):
    source = Path(source)
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as archive:
            with archive.open(_largest_csv(archive)) as file:
                yield from _clean_chunks(file, chunksize)
    else:
        yield from _clean_chunks(source, chunksize)


def _clean_chunks(file, chunksize):
    for chunk in pd.read_csv(file, usecols=_fix_columns, chunksize=chunksize, low_memory=False):
        yield normalize(drop_flagged(chunk))


def drop_flagged(frame):
    frame = frame.rename(columns=lambda c: c.replace("-", "_"))
    keep = pd.Series(True, index=frame.index)
    if "visible" in frame:
        keep &= frame["visible"].astype(str).str.lower() != "false"
    for flag in OUTLIER_FLAGS:
        if flag in frame:
            keep &= frame[flag].astype(str).str.lower() != "true"
    return frame[keep]


def _wanted_columns(name):
    return name.replace("-", "_") in COLUMNS


def _fix_columns(name):
    name = name.replace("-", "_")
    return name in COLUMNS or name in OUTLIER_FLAGS or name == "visible"


def normalize(frame):
    frame = frame.rename(columns=lambda c: COLUMNS.get(c.replace("-", "_"), c))
    if "height_m" not in frame:
        frame["height_m"] = float("nan")
    frame = frame.dropna(subset=["latitude", "longitude", "timestamp"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["individual"] = frame["individual"].astype(str)
    frame = frame.drop_duplicates(["individual", "timestamp"]).sort_values(["individual", "timestamp"])
    return frame[["individual", "timestamp", "latitude", "longitude", "height_m"]].reset_index(drop=True)


