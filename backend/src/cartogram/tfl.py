"""Minimal cached TfL API client (stdlib only)."""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from urllib.error import HTTPError, URLError

from . import config

BASE_URL = "https://api.tfl.gov.uk"
ENV_PATH = config.ROOT / ".env"


def load_env(path: Path = ENV_PATH) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip("\"'")
    return values


def credentials(env: dict[str, str] | None = None) -> dict[str, str]:
    env = env if env is not None else load_env()
    app_id = env.get("TFL_APP_ID") or env.get("TFL_APPID")
    app_key = env.get("TFL_APP_KEY") or env.get("TFL_API_KEY") or env.get("TFL_KEY")
    params: dict[str, str] = {}
    if app_key:
        params["app_key"] = app_key
    if app_id:
        params["app_id"] = app_id
    return params


class TflClient:
    def __init__(
        self,
        auth: dict[str, str] | None = None,
        max_rpm: int | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.auth = auth if auth is not None else credentials()
        self.min_interval = 60 / (max_rpm or (450 if self.auth else 45))
        self.last = 0.0
        self.cache_dir = cache_dir or (config.RAW / "tfl")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, path: str, params: dict[str, str]) -> Path:
        key = json.dumps({"path": path, "params": params}, sort_keys=True)
        return self.cache_dir / f"{hashlib.sha1(key.encode()).hexdigest()}.json"

    def get_json(
        self,
        path: str,
        params: dict[str, str] | None = None,
        *,
        cache_max_age_seconds: float | None = None,
    ):
        merged = dict(self.auth)
        if params:
            merged.update(params)
        cache_path = self._cache_path(path, merged)
        if cache_path.exists():
            age = time.time() - cache_path.stat().st_mtime
            if cache_max_age_seconds is None or age <= cache_max_age_seconds:
                return json.loads(cache_path.read_text(encoding="utf-8"))

        query = urllib.parse.urlencode(merged)
        url = f"{BASE_URL}{path}" + (f"?{query}" if query else "")
        elapsed = time.monotonic() - self.last
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "travel-time-cartogram/0.1",
            },
        )
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    self.last = time.monotonic()
                    data = json.load(resp)
                    cache_path.write_text(
                        json.dumps(data, separators=(",", ":")), encoding="utf-8"
                    )
                    return data
            except HTTPError as err:
                body = err.read().decode("utf-8", errors="replace")
                if err.code == 429 and attempt < 5:
                    m = re.search(r"Try again in (\d+) seconds?", body)
                    time.sleep(
                        max(
                            float(
                                err.headers.get("Retry-After")
                                or (m.group(1) if m else 2)
                            ),
                            self.min_interval,
                        )
                    )
                    continue
                if err.code in {500, 502, 503, 504} and attempt < 5:
                    time.sleep(2 + attempt * 2)
                    continue
                raise RuntimeError(
                    f"TfL HTTP {err.code} for {path}: {body[:300]}"
                ) from err
            except (URLError, TimeoutError, OSError) as err:
                if attempt < 5:
                    time.sleep(2 + attempt)
                    continue
                raise RuntimeError(f"TfL request failed for {path}: {err}") from err
        raise RuntimeError(f"TfL request failed for {path}: retries exhausted")
