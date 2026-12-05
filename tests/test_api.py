import pytest
from fastapi.testclient import TestClient

from movingbirds import api, config
from movingbirds.cache import write_json


@pytest.fixture
def client(tmp_path):
    original_cache_dir = api.app.state.cache_dir
    api.app.state.cache_dir = tmp_path
    yield TestClient(api.app)
    api.app.state.cache_dir = original_cache_dir


def test_root_redirects_to_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize("endpoint, name, command", [
    ("/api/prediction", config.PREDICTION_CACHE_FILE, "predict"),
    ("/api/flight", config.FLIGHT_CACHE_FILE, "fly"),
])
def test_cached_results_are_served_once_they_exist(client, tmp_path, endpoint, name, command):
    missing = client.get(endpoint)
    assert missing.status_code == 404 and command in missing.json()["detail"]
    write_json(tmp_path / name, {"MetaData": {"mode": command}})
    response = client.get(endpoint)
    assert response.status_code == 200
    assert response.json()["MetaData"]["mode"] == command
