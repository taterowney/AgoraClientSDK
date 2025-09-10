"""
Agora Client SDK

Lightweight Python client for the Agora backend (FastAPI) with:
- HTTP helpers for the REST API
- A context-managed WebSocket client for real-time updates

Dependencies (install in your environment):
- requests
- websocket-client  (for the sync WebSocket context manager)

Usage example:

    from api import AgoraClient, AgoraWebSocket

    client = AgoraClient()
    username, api_key = client.register_user("alice")
    # API key is now set on the client automatically
    client.create_agent("agent1")

    # Receive job updates (uses env/global AGORA_API_KEY if not passed)
    with AgoraWebSocket() as ws:
        for msg in ws.iter_messages(timeout=10):
            print("WS:", msg)

Written by Tate Rowney
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple, Union
from urllib.parse import urljoin, urlparse
from fractions import Fraction
import os
from pydantic import BaseModel
from datetime import datetime

import requests


# -----------------------------
# Helpers
# -----------------------------

class FractionModel(BaseModel):
    numerator: int
    denominator: int

    def to_fraction(self) -> Fraction:
        """Convert to Python Fraction object"""
        return Fraction(self.numerator, self.denominator)

    @classmethod
    def from_fraction(cls, frac: Fraction) -> "FractionModel":
        """Create from Python Fraction object"""
        return cls(numerator=frac.numerator, denominator=frac.denominator)


class UserRegistrationRequest(BaseModel):
    username: str


class UserRegistrationResponse(BaseModel):
    username: str
    api_key: str


class ApiKeyResponse(BaseModel):
    key_id: str
    api_key: str


class AgentCreationRequest(BaseModel):
    agent_id: str


class ContributionRequest(BaseModel):
    desired_name: str
    file_content: str


class ContributionResponse(BaseModel):
    name: str
    success: bool
    error_msg: Optional[str] = None
    solved_targets: Optional[List[str]] = None


class TargetRequest(BaseModel):
    desired_name: str
    importless_target_content: str


class OfferInputData(BaseModel):
    asset: str
    quantity: FractionModel
    valid_takers: Optional[List[str]] = None


class PortfolioAndOffersRequest(BaseModel):
    cash_gain: FractionModel
    private_assets: Dict[str, str]  # asset_id -> asset string
    offer_inputs_data: List[OfferInputData]


class TakeOfferRequest(BaseModel):
    offer_id: str
    demanded_quantity: FractionModel


class LibraryFile(BaseModel):
    filename: str
    content: str


class LibraryFileName(BaseModel):
    filename: str


class SearchResult(BaseModel):
    name: str
    content: str
    file: str
    module: str
    kind: str
    query_type: str
    file_content: str
    start_line: int


class Target(BaseModel):
    target_id: str
    content: str
    status: Optional[Dict[str, Any]] = None


class User(BaseModel):
    username: str
    owned_agents: List[str]


class Agent(BaseModel):
    agent_id: str
    owner: Optional[str] = None


class Offer(BaseModel):
    offer_id: str
    asset_str: str  # Asset as string
    quantity: FractionModel
    owner: str
    valid_takers: Optional[List[str]] = None


class Holdings(BaseModel):
    cash_gain: FractionModel
    private_assets: Dict[str, str]  # asset_id -> asset string
    owned_offers: Dict[str, Dict[str, Any]]  # offer_id -> offer data


class MessageResponse(BaseModel):
    message: str


class AgentExitResponse(BaseModel):
    message: str
    final_cash: Optional[FractionModel] = None


class JobInfo(BaseModel):
    job_id: str


class JobStatus(BaseModel):
    job_id: str
    status: str
    created_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Optional[Any] = None
    error: Optional[str] = None



def _to_fraction(value: Union[str, int, float, Fraction]) -> Fraction:
    """Coerce a value to fractions.Fraction.

    Accepts values like "1/3", 0.5, 1, or Fraction.
    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    if isinstance(value, float):
        # Avoid float rounding surprises by using as_integer_ratio
        return Fraction(value).limit_denominator()
    if isinstance(value, str):
        return Fraction(value)
    raise TypeError(f"Unsupported fraction-like value: {value!r}")


def _fraction_model(value: Union[str, int, float, Fraction]) -> Dict[str, int]:
    f = _to_fraction(value)
    # Normalize sign to numerator
    sign = -1 if f < 0 else 1
    return {"numerator": sign * abs(f.numerator), "denominator": abs(f.denominator)}


def _ws_url_from_http(base_url: str) -> str:
    """Convert an HTTP(S) base URL to WS(S) endpoint for /ws.

    This constructs <ws(s)>://<host>/ws, ignoring any path/query on the base URL.
    """
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https", "ws", "wss"}:
        raise ValueError(f"Unsupported scheme in base_url: {base_url}")
    scheme = "wss" if parsed.scheme == "https" else ("ws" if parsed.scheme == "http" else parsed.scheme)
    return f"{scheme}://{parsed.netloc}/ws"


# -----------------------------
# REST API Client
# -----------------------------


class AgoraClient:
    """Synchronous client for the Agora FastAPI backend."""

    def __init__(self, base_url: str = "https://agora.stagiralabs.com/", api_key: Optional[str] = None, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/") + "/"
        # Discover API key from constructor, env var, or module-global
        discovered_key = api_key or os.getenv("AGORA_API_KEY") or globals().get("AGORA_API_KEY")  # type: ignore[arg-type]
        self._api_key: Optional[str] = discovered_key
        self.timeout = timeout
        self._session = requests.Session()

    # ---- Internal HTTP helpers ----
    def _headers(self, extra: Optional[Dict[str, str]] = None, *, require_auth: bool = False) -> Dict[str, str]:
        if require_auth and not self._api_key:
            raise RuntimeError(
                "API key is required but not set. Pass api_key to AgoraClient(), set AGORA_API_KEY env var, or call register_user()."
            )
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if extra:
            headers.update(extra)
        return headers

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None, *, require_auth: bool = False) -> Any:
        url = urljoin(self.base_url, path.lstrip("/"))
        resp = self._session.get(url, headers=self._headers(require_auth=require_auth), params=params, timeout=self.timeout)
        self._raise_for_status(resp)
        return resp.json()

    def _post(self, path: str, payload: Any = None, params: Optional[Dict[str, Any]] = None, *, require_auth: bool = False) -> Any:
        url = urljoin(self.base_url, path.lstrip("/"))
        data = json.dumps(payload) if payload is not None else None
        resp = self._session.post(url, headers=self._headers(require_auth=require_auth), params=params, data=data, timeout=self.timeout)
        self._raise_for_status(resp)
        return resp.json() if resp.content else None

    def _delete(self, path: str, *, require_auth: bool = False) -> Any:
        url = urljoin(self.base_url, path.lstrip("/"))
        resp = self._session.delete(url, headers=self._headers(require_auth=require_auth), timeout=self.timeout)
        self._raise_for_status(resp)
        return resp.json() if resp.content else None

    @staticmethod
    def _raise_for_status(resp: requests.Response) -> None:
        try:
            resp.raise_for_status()
        except requests.HTTPError as e:
            detail = None
            try:
                detail = resp.json()
            except Exception:
                detail = resp.text
            raise requests.HTTPError(f"HTTP {resp.status_code} error: {detail}") from e

    # ---- Session / auth ----
    def set_api_key(self, api_key: str) -> None:
        self._api_key = api_key

    @property
    def api_key(self) -> Optional[str]:
        return self._api_key

    # ---- Read-only endpoints ----
    def get_library(self) -> List[LibraryFile]:
        data = self._get("api/library", require_auth=False)
        return [LibraryFile(**item) for item in data]

    def get_library_file(self, filename: str) -> LibraryFile:
        data = self._get("api/library_file", params={"file_name": filename}, require_auth=False)
        return LibraryFile(**data)

    def search(self, query: str, k: int) -> List[SearchResult]:
        data = self._get("api/search", params={"query": query, "k": k}, require_auth=False)
        return [SearchResult(**item) for item in data]

    def check_potential_contributions(self, contributions: Iterable[Tuple[str, str]]) -> List[ContributionResponse]:
        payload = [
            {"desired_name": name, "file_content": content}
            for name, content in contributions
        ]
        data = self._post("api/check_potential_contributions", payload, require_auth=False)
        return [ContributionResponse(**item) for item in data]

    def get_targets(self) -> List[Target]:
        data = self._get("api/targets", require_auth=False)
        return [Target(**item) for item in data]

    def get_target_file(self, target_id: str) -> Target:
        data = self._get("api/target_file", params={"target_id": target_id}, require_auth=False)
        return Target(**data)

    def get_offers(self) -> Dict[str, Offer]:
        raw = self._get("api/offers", require_auth=False)
        result: Dict[str, Offer] = {}
        for offer_id, offer_data in raw.items():
            if isinstance(offer_data, dict) and "offer_id" not in offer_data:
                offer_data = {"offer_id": offer_id, **offer_data}
            result[offer_id] = Offer(**offer_data)
        return result

    def get_users(self) -> List[User]:
        data = self._get("api/users", require_auth=True)
        return [User(**item) for item in data]

    def get_agents(self) -> Dict[str, Agent]:
        raw = self._get("api/agents", require_auth=True)
        result: Dict[str, Agent] = {}
        for agent_id, agent_data in raw.items():
            if isinstance(agent_data, dict):
                result[agent_id] = Agent(agent_id=agent_id, owner=agent_data.get("owner"))
            else:
                result[agent_id] = Agent(agent_id=agent_id, owner=None)
        return result

    def get_agent_holdings(self, agent_id: str) -> Holdings:
        data = self._get(f"api/agents/{agent_id}/holdings", require_auth=True)
        return Holdings(**data)

    # ---- Authentication ----
    def register_user(self, username: str) -> UserRegistrationResponse:
        """Create a new user account; returns UserRegistrationResponse and sets the API key."""
        data = self._post("api/auth/register", {"username": username}, require_auth=False)
        resp = UserRegistrationResponse(**data)
        self.set_api_key(resp.api_key)
        return resp

    def create_api_key(self) -> ApiKeyResponse:
        """Create an additional API key for the current user; returns ApiKeyResponse."""
        data = self._post("api/auth/keys", require_auth=True)
        return ApiKeyResponse(**data)

    def revoke_api_key(self, key_id: str) -> MessageResponse:
        data = self._delete(f"api/auth/keys/{key_id}", require_auth=True)
        return MessageResponse(**data)

    # ---- Agent management ----
    def create_agent(self, agent_id: str) -> MessageResponse:
        data = self._post("api/agents", {"agent_id": agent_id}, require_auth=True)
        return MessageResponse(**data)

    def exit_agent(self, agent_id: str) -> AgentExitResponse:
        data = self._post(f"api/agents/{agent_id}/exit", require_auth=True)
        # Coerce nested final_cash into FractionModel if server provides dict form
        if isinstance(data, dict) and "final_cash" in data and isinstance(data["final_cash"], dict):
            data["final_cash"] = FractionModel(**data["final_cash"])  # type: ignore[assignment]
        return AgentExitResponse(**data)

    # ---- Market interactions ----
    def submit_contribution(self, agent_id: str, desired_name: str, file_content: str) -> JobInfo:
        data = self._post(
            f"api/agents/{agent_id}/contribution",
            {"desired_name": desired_name, "file_content": file_content},
            require_auth=True,
        )
        return JobInfo(**data)

    def submit_target(self, agent_id: str, desired_name: str, importless_target_content: str) -> JobInfo:
        data = self._post(
            f"api/agents/{agent_id}/target",
            {"desired_name": desired_name, "importless_target_content": importless_target_content},
            require_auth=True,
        )
        return JobInfo(**data)

    def modify_portfolio_and_new_offers(
        self,
        agent_id: str,
        cash_gain: Union[str, int, float, Fraction],
        private_assets: Dict[str, str],  # asset_id -> asset string
        offer_inputs: Iterable[Dict[str, Any]],
    ) -> JobInfo:
        """Modify holdings and create offers.

        offer_inputs: iterable of dicts with keys:
            - asset (str)
            - quantity (Fraction-like)
            - valid_takers (optional list[str])
        """
        encoded_offers = []
        for oi in offer_inputs:
            encoded_offers.append(
                {
                    "asset": oi["asset"],
                    "quantity": _fraction_model(oi["quantity"]),
                    "valid_takers": oi.get("valid_takers"),
                }
            )

        payload = {
            "cash_gain": _fraction_model(cash_gain),
            "private_assets": private_assets,
            "offer_inputs_data": encoded_offers,
        }
        data = self._post(
            f"api/agents/{agent_id}/portfolio-and-new-offers",
            payload,
            require_auth=True,
        )
        return JobInfo(**data)

    def take_from_offer(
        self, agent_id: str, offer_id: str, demanded_quantity: Union[str, int, float, Fraction]
    ) -> JobInfo:
        payload = {
            "offer_id": offer_id,
            "demanded_quantity": _fraction_model(demanded_quantity),
        }
        data = self._post(
            f"api/agents/{agent_id}/take-from-offer",
            payload,
            require_auth=True,
        )
        return JobInfo(**data)

    # ---- Jobs ----
    def get_job_status(self, job_id: str) -> JobStatus:
        data = self._get(f"api/jobs/{job_id}", require_auth=True)
        return JobStatus(**data)

    def wait_for_job(
        self, job_id: str, *, timeout: float = 30.0, poll_interval: float = 0.2
    ) -> JobStatus:
        """Poll the server until a job completes or fails.

        Returns the job status payload.
        """
        deadline = time.time() + timeout
        last: Optional[JobStatus] = None
        while time.time() < deadline:
            last = self.get_job_status(job_id)
            status = last.status if last else None
            if status in {"completed", "failed"}:
                return last
            time.sleep(poll_interval)
        # Final attempt
        return self.get_job_status(job_id)


# -----------------------------
# WebSocket Client (context-managed)
# -----------------------------


class AgoraWebSocket:
    """Context-managed WebSocket client for real-time updates.

    Uses websocket-client under the hood. Provides an iterator over messages as Python dicts.
    """

    def __init__(
        self,
        base_url: str = "https://agora.stagiralabs.com/",
        api_key: Optional[str] = None,
        on_message: Optional[callable] = None,
        subprotocols: Optional[List[str]] = None,
    ):
        self.base_url = base_url
        # Auto-discover API key like the HTTP client, if not explicitly provided
        self.api_key = api_key or os.getenv("AGORA_API_KEY") or globals().get("AGORA_API_KEY")  # type: ignore[assignment]
        self.on_message_cb = on_message
        self.subprotocols = subprotocols

        self._ws_app = None  # type: ignore
        self._thread: Optional[threading.Thread] = None
        self._messages: "queue.Queue[str]" = None  # type: ignore
        self._stop = threading.Event()

    def __enter__(self) -> "AgoraWebSocket":
        try:
            from websocket import WebSocketApp  # type: ignore
        except Exception as e:
            raise ImportError(
                "websocket-client is required for AgoraWebSocket. Install with: pip install websocket-client"
            ) from e

        import queue

        ws_url = _ws_url_from_http(self.base_url)
        headers = []
        if self.api_key:
            headers.append(f"Authorization: Bearer {self.api_key}")

        self._messages = queue.Queue()

        def _on_message(_, message: str):
            if self.on_message_cb:
                try:
                    self.on_message_cb(json.loads(message))
                except Exception:
                    # If callback fails, still enqueue raw message
                    pass
            self._messages.put(message)

        def _on_error(_, error):
            # Push error into queue as a special message
            self._messages.put(json.dumps({"type": "error", "error": str(error)}))

        def _on_close(_, status_code, msg):
            self._messages.put(json.dumps({"type": "closed", "code": status_code, "reason": msg}))
            self._stop.set()

        self._ws_app = WebSocketApp(
            ws_url,
            header=headers,
            on_message=_on_message,
            on_error=_on_error,
            on_close=_on_close,
            subprotocols=self.subprotocols,
        )

        def _run():
            # run_forever blocks; exit when server closes or stop is set
            self._ws_app.run_forever()

        self._thread = threading.Thread(target=_run, name="AgoraWebSocket", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def iter_messages(self, timeout: Optional[float] = None) -> Iterator[Dict[str, Any]]:
        """Yield JSON-decoded messages until the socket is closed.

        If timeout is provided, iteration stops after the timeout with StopIteration.
        """
        if self._messages is None:
            raise RuntimeError("WebSocket not started. Use within a 'with' block.")
        import queue

        end_time = None if timeout is None else (time.time() + timeout)
        while not self._stop.is_set():
            remaining = None if end_time is None else max(0.0, end_time - time.time())
            if end_time is not None and remaining == 0:
                return
            try:
                raw = self._messages.get(timeout=remaining)
            except queue.Empty:
                return
            try:
                yield json.loads(raw)
            except Exception:
                # Fallback to raw string if not JSON
                yield {"type": "raw", "data": raw}

    def send_text(self, text: str) -> None:
        if not self._ws_app:
            raise RuntimeError("WebSocket not started. Use within a 'with' block.")
        try:
            self._ws_app.send(text)
        except Exception as e:
            raise RuntimeError(f"Failed to send message: {e}")

    def close(self):
        self._stop.set()
        if self._ws_app is not None:
            try:
                self._ws_app.close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2)


__all__ = [
    "AgoraClient",
    "AgoraWebSocket",
    "Agent",
    "Target"
]
