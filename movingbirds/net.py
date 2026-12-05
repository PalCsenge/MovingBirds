import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from movingbirds.config import HTTP_TIMEOUT_SECONDS, USER_AGENT


def create_session(retry_statuses=(429, 500, 502, 503, 504)):
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    retry = Retry(
        total=4,
        backoff_factor=1.5,
        status_forcelist=retry_statuses,
        allowed_methods=("GET",),
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def get_json(session, url, params=None, headers=None):
    response = session.get(url, params=params, headers=headers, timeout=HTTP_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()
