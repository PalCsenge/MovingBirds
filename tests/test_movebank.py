import zipfile

import pandas as pd

from movingbirds.sources import movebank

REPOSITORY_CSV = """event-id,visible,timestamp,location-long,location-lat,ground-speed,height-above-ellipsoid,individual-local-identifier,study-name
2,true,2014-08-01 02:01:24.000,8.93150,47.75157,0.1,461.9,Balou,Fall migration
1,true,2014-08-01 02:01:23.000,8.93149,47.751562,0.07,461.8,Balou,Fall migration
3,true,2014-08-01 02:01:23.000,8.90000,47.70000,0.0,,Kim,Fall migration
"""


def test_read_tracks_normalises_repository_export(tmp_path):
    path = tmp_path / "gps.csv"
    path.write_text(REPOSITORY_CSV, encoding="utf-8")
    tracks = movebank.read_tracks(path)
    assert list(tracks.columns) == ["individual", "timestamp", "latitude", "longitude", "height_m"]
    assert list(tracks.individual) == ["Balou", "Balou", "Kim"]
    assert tracks.timestamp.is_monotonic_increasing is False or tracks.timestamp.iloc[0] < tracks.timestamp.iloc[1]
    assert str(tracks.timestamp.dt.tz) == "UTC"
    assert pd.isna(tracks.height_m.iloc[2])


def test_read_tracks_from_zip(tmp_path):
    path = tmp_path / "gps.csv.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("__MACOSX/._gps.csv", "")
        archive.writestr("gps.csv", REPOSITORY_CSV)
    assert len(movebank.read_tracks(path)) == 3


class FakeResponse:
    def __init__(self, text, status_code=200):
        self.text, self.status_code = text, status_code

    def raise_for_status(self):
        pass


class FakeSession:
    def __init__(self, response):
        self.response, self.calls = response, []

    def get(self, url, **kwargs):
        self.calls.append(kwargs)
        return self.response
