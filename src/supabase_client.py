"""Thread-safe Supabase PostgREST HTTPS client for VisionLogix.

Connects using `SUPABASE_URL` and `SUPABASE_ANON_KEY` (or optional backend-only
`SUPABASE_SERVICE_ROLE_KEY`) from the root `.env` file via `httpx`.

Never falls back to SQLite and never exposes API keys in logs or API responses.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from dotenv import load_dotenv
import httpx

logger = logging.getLogger("visionlogix.supabase")

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH, override=False)

SUPABASE_PROVIDER = "Supabase REST (HTTPS)"
REQUIRED_TABLES: Tuple[str, ...] = (
    "packing_orders",
    "packing_events",
    "detection_logs",
    "warehouse_shelves",
    "inventory_items",
    "routing_logs",
    "mistake_predictions",
    "snapshots",
)

_PLACEHOLDER_MARKERS = ("PROJECT_REF", "YOUR_SUPABASE", "CHANGE_ME", "YOUR_ANON_KEY")

_state_lock = threading.Lock()
_status: Dict[str, Any] = {
    "configured": False,
    "connected": False,
    "provider": SUPABASE_PROVIDER,
    "app_env": os.getenv("APP_ENV", "development"),
    "tables_initialized": False,
    "missing_tables": [],
    "last_connected_at": None,
    "last_checked_at": None,
    "last_error": None,
    "host_hint": None,
}


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_placeholder(val: str) -> bool:
    upper = val.upper()
    return any(m in upper for m in _PLACEHOLDER_MARKERS)


def _get_credentials() -> Tuple[Optional[str], Optional[str]]:
    """Return (supabase_url, api_key) or (None, None) if unconfigured."""
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    # Normalize if user pasted full PostgREST base URL ending in /rest/v1
    if url.endswith("/rest/v1"):
        url = url[:-len("/rest/v1")].rstrip("/")
    # Prefer optional backend-only service_role key if supplied, else anon key
    key = (
        os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        or os.getenv("SUPABASE_ANON_KEY", "").strip()
    )
    if not url or not key:
        return None, None
    if _is_placeholder(url) or _is_placeholder(key):
        return None, None
    if not (url.startswith("https://") or url.startswith("http://")):
        return None, None
    return url, key


def _host_hint(url: str) -> Optional[str]:
    try:
        host = urlparse(url).hostname
        if host and "supabase" in host.lower():
            return "supabase-managed-host"
        return host
    except Exception:
        return None


def _sanitize_error(exc_or_msg: Any) -> str:
    msg = str(exc_or_msg)
    for env_name in ("SUPABASE_ANON_KEY", "SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_URL", "DATABASE_URL"):
        secret = os.getenv(env_name, "").strip()
        if secret:
            msg = msg.replace(secret, f"[REDACTED_{env_name}]")
    if len(msg) > 260:
        msg = msg[:257] + "..."
    return msg


def _headers(api_key: str, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    hdrs = {
        "apikey": api_key,
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra:
        hdrs.update(extra)
    return hdrs


class SupabaseAPIError(RuntimeError):
    """Sanitized error raised on Supabase REST failures."""

    def __init__(self, message: str, status_code: int = 503):
        super().__init__(_sanitize_error(message))
        self.status_code = status_code


class SupabaseRestClient:
    """Lightweight synchronous PostgREST wrapper for VisionLogix."""

    def __init__(self, timeout_sec: float = 8.0):
        self.timeout_sec = timeout_sec

    def _timeout(self) -> float:
        try:
            return float(os.getenv("SUPABASE_TIMEOUT_SEC", str(self.timeout_sec)))
        except ValueError:
            return self.timeout_sec

    def is_configured(self) -> bool:
        url, key = _get_credentials()
        return url is not None and key is not None

    def is_available(self) -> bool:
        with _state_lock:
            return bool(_status["connected"])

    def get_status(self) -> Dict[str, Any]:
        with _state_lock:
            return dict(_status)

    def _mark_success(self, host_hint: Optional[str], tables_ok: Optional[bool] = None, missing: Optional[List[str]] = None) -> None:
        now = _utcnow_iso()
        with _state_lock:
            _status["configured"] = True
            _status["connected"] = True
            _status["app_env"] = os.getenv("APP_ENV", "").strip() or "development"
            _status["host_hint"] = host_hint
            _status["last_connected_at"] = now
            _status["last_checked_at"] = now
            if tables_ok is not None:
                _status["tables_initialized"] = tables_ok
            if missing is not None:
                _status["missing_tables"] = missing
            _status["last_error"] = None

    def _mark_error(self, configured: bool, err: Any, host_hint: Optional[str] = None) -> None:
        with _state_lock:
            _status["configured"] = configured
            _status["connected"] = False
            _status["app_env"] = os.getenv("APP_ENV", "").strip() or "development"
            if host_hint is not None:
                _status["host_hint"] = host_hint
            _status["last_checked_at"] = _utcnow_iso()
            _status["last_error"] = _sanitize_error(err)

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, str]] = None,
        json_body: Any = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> httpx.Response:
        url, key = _get_credentials()
        if not url or not key:
            err = "SUPABASE_URL or SUPABASE_ANON_KEY is not configured in .env."
            self._mark_error(False, err)
            raise SupabaseAPIError(err, status_code=503)

        hint = _host_hint(url)
        full_url = f"{url}{path}"
        try:
            with httpx.Client(timeout=self._timeout()) as client:
                resp = client.request(
                    method=method,
                    url=full_url,
                    params=params,
                    json=json_body,
                    headers=_headers(key, extra_headers),
                )
        except httpx.HTTPError as exc:
            self._mark_error(True, f"Network error connecting to Supabase: {exc}", host_hint=hint)
            raise SupabaseAPIError(f"Network error connecting to Supabase: {exc}", status_code=503)

        if resp.status_code in (401, 403):
            detail = f"Supabase rejected credentials or RLS denied access (HTTP {resp.status_code})."
            self._mark_error(True, detail, host_hint=hint)
            raise SupabaseAPIError(detail, status_code=resp.status_code)

        if resp.status_code == 409:
            raise SupabaseAPIError("Database constraint conflict (duplicate or invalid reference).", status_code=409)

        if resp.status_code >= 400:
            body_text = ""
            try:
                data = resp.json()
                body_text = data.get("message") or data.get("error") or str(data)
            except Exception:
                body_text = resp.text[:200]
            if resp.status_code == 404 or "PGRST205" in body_text or "Could not find the table" in body_text:
                msg = f"Supabase table missing ({body_text}). Run supabase_schema.sql in Supabase SQL Editor."
                self._mark_error(True, msg, host_hint=hint)
                raise SupabaseAPIError(msg, status_code=503)
            msg = f"Supabase REST error (HTTP {resp.status_code}): {body_text}"
            self._mark_error(True, msg, host_hint=hint)
            raise SupabaseAPIError(msg, status_code=503)

        self._mark_success(hint)
        return resp

    def check_connection(self, verify_tables: bool = True) -> Dict[str, Any]:
        """Verify live HTTPS connectivity and optionally check all 8 required tables."""
        url, key = _get_credentials()
        if not url or not key:
            self._mark_error(
                False,
                "SUPABASE_URL and SUPABASE_ANON_KEY are not configured in .env.",
            )
            return self.get_status()

        hint = _host_hint(url)
        missing: List[str] = []

        try:
            with httpx.Client(timeout=self._timeout()) as client:
                # Probe a real table directly instead of /rest/v1/, because newer Supabase
                # projects restrict the OpenAPI root endpoint to `service_role` only.
                tables_to_check = REQUIRED_TABLES if verify_tables else (REQUIRED_TABLES[0],)
                saw_reachable_response = False

                for tbl in tables_to_check:
                    probe = client.get(
                        f"{url}/rest/v1/{tbl}",
                        params={"select": "id", "limit": "0"},
                        headers=_headers(key),
                    )
                    if probe.status_code in (401, 403):
                        # Distinguish true invalid anon key from RLS denial
                        body = probe.text.lower()
                        if "invalid api key" in body or "jwt" in body:
                            self._mark_error(
                                True,
                                f"Supabase authentication failed (HTTP {probe.status_code}). Verify SUPABASE_ANON_KEY.",
                                host_hint=hint,
                            )
                            return self.get_status()
                        # RLS denied means credentials authenticated & table exists
                        saw_reachable_response = True
                        continue
                    if probe.status_code == 404 or "PGRST205" in probe.text:
                        # Authenticated successfully; table just hasn't been created yet
                        saw_reachable_response = True
                        missing.append(tbl)
                        continue
                    if probe.status_code >= 500:
                        self._mark_error(
                            True,
                            f"Supabase endpoint returned HTTP {probe.status_code}.",
                            host_hint=hint,
                        )
                        return self.get_status()
                    saw_reachable_response = True

                if not saw_reachable_response:
                    self._mark_error(True, "Unable to verify Supabase REST connectivity.", host_hint=hint)
                    return self.get_status()

            tables_ok = len(missing) == 0 if verify_tables else _status["tables_initialized"]
            self._mark_success(hint, tables_ok=tables_ok, missing=missing)
            if missing:
                with _state_lock:
                    _status["last_error"] = (
                        f"Connected, but {len(missing)} table(s) missing: {', '.join(missing)}. "
                        "Run supabase_schema.sql in Supabase SQL Editor."
                    )
        except Exception as exc:
            self._mark_error(True, f"Supabase HTTPS connection failed: {exc}", host_hint=hint)

        return self.get_status()

    # -------------------------------------------------------------------------
    # Generic CRUD helpers
    # -------------------------------------------------------------------------

    def list_rows(
        self,
        table: str,
        filters: Optional[Dict[str, str]] = None,
        order_by: str = "created_at",
        desc: bool = True,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        params: Dict[str, str] = {
            "select": "*",
            "order": f"{order_by}.{'desc' if desc else 'asc'}",
            "limit": str(max(1, min(limit, 500))),
            "offset": str(max(0, offset)),
        }
        if filters:
            params.update(filters)
        resp = self._request("GET", f"/rest/v1/{table}", params=params)
        data = resp.json()
        return data if isinstance(data, list) else []

    def count_rows(self, table: str) -> int:
        resp = self._request(
            "GET",
            f"/rest/v1/{table}",
            params={"select": "id", "limit": "1"},
            extra_headers={"Prefer": "count=exact"},
        )
        content_range = resp.headers.get("Content-Range", "")
        if "/" in content_range:
            total = content_range.split("/")[-1]
            if total.isdigit():
                return int(total)
        data = resp.json()
        return len(data) if isinstance(data, list) else 0

    def insert_row(self, table: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        resp = self._request(
            "POST",
            f"/rest/v1/{table}",
            json_body=payload,
            extra_headers={"Prefer": "return=representation"},
        )
        rows = resp.json()
        if isinstance(rows, list) and rows:
            return rows[0]
        return rows if isinstance(rows, dict) else payload

    def update_rows(
        self,
        table: str,
        filters: Dict[str, str],
        payload: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        resp = self._request(
            "PATCH",
            f"/rest/v1/{table}",
            params=filters,
            json_body=payload,
            extra_headers={"Prefer": "return=representation"},
        )
        rows = resp.json()
        return rows if isinstance(rows, list) else []

    def delete_rows(self, table: str, filters: Dict[str, str]) -> List[Dict[str, Any]]:
        resp = self._request(
            "DELETE",
            f"/rest/v1/{table}",
            params=filters,
            extra_headers={"Prefer": "return=representation"},
        )
        rows = resp.json()
        return rows if isinstance(rows, list) else []

    def get_table_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for tbl in REQUIRED_TABLES:
            counts[tbl] = self.count_rows(tbl)
        return counts


# Global singleton client
supabase_client = SupabaseRestClient()
