"""
Worker Registry, Session Management, Sequence Tracking, and Watchdog Reaper for Viento Gateway.

Maintains active edge worker reverse tunnel sessions, enforces directional monotonic
sequence numbers, manages model indexing for load balancing, and executes background
eviction sweeps for silent/unresponsive edge nodes.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set

from viento.protocol.envelope import HardwareSpecs, ModelInfo, ProtocolEnvelope
from viento.protocol.validator import SequenceError

logger = logging.getLogger("viento.server.registry")


class SessionState(str, Enum):
    """Lifecycle states of an edge worker WebSocket reverse tunnel session."""

    CONNECTING = "connecting"
    REGISTERED = "registered"
    ACTIVE = "active"
    EVICTED = "evicted"
    DISCONNECTED = "disconnected"


@dataclass
class WorkerSession:
    """
    Represents an active edge worker connection and its reverse tunnel state.

    Maintains hardware capabilities, supported models, live WebSocket connection handle,
    in-flight job capacity, and strict directional monotonic sequence counters.
    """

    session_id: str
    runtime_id: str
    runtime_name: str
    websocket: Any  # Starlette/FastAPI WebSocket or test mock
    hardware: HardwareSpecs = field(default_factory=HardwareSpecs)
    models: List[ModelInfo] = field(default_factory=list)
    supported_models: List[str] = field(default_factory=list)
    connected_at: float = field(default_factory=time.time)
    last_heartbeat: float = field(default_factory=time.time)
    active_jobs: int = 0
    max_concurrency: int = 4
    state: SessionState = SessionState.CONNECTING
    seq_incoming: int = 0
    seq_outgoing: int = 0
    metrics: Dict[str, Any] = field(default_factory=dict)
    api_key: Optional[str] = None
    expires_at: Optional[float] = None
    in_flight_jobs: Set[str] = field(default_factory=set)
    _send_lock_obj: Optional[asyncio.Lock] = field(default=None, repr=False, compare=False)

    @property
    def _send_lock(self) -> asyncio.Lock:
        """Lazily initialize asyncio.Lock inside running event loop for Python 3.9 compatibility."""
        if self._send_lock_obj is None:
            self._send_lock_obj = asyncio.Lock()
        return self._send_lock_obj

    @_send_lock.setter
    def _send_lock(self, val: Optional[asyncio.Lock]) -> None:
        self._send_lock_obj = val

    def validate_and_advance_incoming_sequence(self, sequence: int, strict: bool = True) -> bool:
        """
        Validates incoming sequence number against expected monotonic sequence.

        Protocol Invariant:
        Incoming sequence from edge worker must start at 0 (HELLO frame) and strictly
        increment by 1 for each frame received. Gaps and duplicates violate protocol.

        Args:
            sequence: Sequence number on incoming ProtocolEnvelope.
            strict: If True, raises SequenceError on gap or duplicate.

        Returns:
            True if sequence is valid and counter advanced.

        Raises:
            SequenceError: If sequence number is out of order, duplicated, or has gaps.
        """
        expected = self.seq_incoming
        if sequence == expected:
            self.seq_incoming += 1
            return True
        elif sequence < expected:
            reason = f"duplicate_or_replayed_frame (received {sequence}, expected {expected})"
            if strict:
                raise SequenceError(self.session_id, expected, sequence, reason)
            return False
        else:
            reason = f"sequence_gap_detected (received {sequence}, expected {expected}, skipped {sequence - expected} frames)"
            if strict:
                raise SequenceError(self.session_id, expected, sequence, reason)
            return False

    def get_next_outgoing_sequence(self) -> int:
        """
        Returns the current outgoing sequence number and increments the counter by 1.

        Protocol Invariant:
        Outgoing sequence from gateway to worker starts at 0 for WELCOME frame on a new
        session, and increments by 1 for every subsequent frame emitted.
        """
        seq = self.seq_outgoing
        self.seq_outgoing += 1
        return seq

    async def send_envelope(self, envelope: ProtocolEnvelope) -> None:
        """
        Thread/async-safe frame transmission across the reverse tunnel.
        Acquires _send_lock, assigns directional monotonic sequence number,
        stamps session_id, and transmits JSON serialized envelope over the active WebSocket.
        """
        if not self.websocket:
            raise RuntimeError(
                f"Cannot send envelope: session {self.session_id} has no active websocket"
            )

        async with self._send_lock:
            envelope.sequence = self.seq_outgoing
            self.seq_outgoing += 1
            envelope.session_id = self.session_id
            await self.websocket.send_text(envelope.to_json())

    def is_alive(self, timeout_seconds: float = 45.0, now: Optional[float] = None) -> bool:
        """Checks if session has received a heartbeat within the allowable timeout deadline."""
        current_time = now if now is not None else time.time()
        return (current_time - self.last_heartbeat) <= timeout_seconds


class WorkerRegistry:
    """
    Async-safe and thread-safe registry managing edge worker reverse tunnel sessions.

    Provides:
    - O(1) session lookups and model indexing
    - Least-Active-Jobs load balancing support
    - Concurrency and in-flight capacity management
    - Background watchdog reaper task for heartbeat eviction (>45s)
    - Clean deregistration on worker disconnection
    """

    def __init__(
        self,
        heartbeat_timeout_seconds: float = 45.0,
        heartbeat_interval_seconds: float = 15.0,
        reaper_interval_seconds: float = 5.0,
        on_session_evicted: Optional[Callable[[WorkerSession], Any]] = None,
    ):
        self.heartbeat_timeout_seconds = heartbeat_timeout_seconds
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.reaper_interval_seconds = reaper_interval_seconds
        self.on_session_evicted = on_session_evicted

        # Primary index: session_id -> WorkerSession
        self._sessions: Dict[str, WorkerSession] = {}
        # Inverted model index: model_name -> Set[session_id]
        self._model_index: Dict[str, Set[str]] = {}
        # Runtime mapping: runtime_id -> session_id (prevents duplicate sessions per node)
        self._runtime_index: Dict[str, str] = {}

        self._lock: Optional[asyncio.Lock] = None
        self._watchdog_task: Optional[asyncio.Task] = None
        self._is_running: bool = False

    def _get_lock(self) -> asyncio.Lock:
        """Lazily initialize asyncio.Lock inside running event loop."""
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def register_session(self, session: WorkerSession) -> None:
        """
        Registers a worker session and updates secondary model and runtime indices.

        If a previous session existed for the same runtime_id, the old session is cleaned
        up to prevent ghost sessions in the routing table.
        """
        async with self._get_lock():
            # Clean up old session if runtime reconnected with new session_id
            existing_session_id = self._runtime_index.get(session.runtime_id)
            if existing_session_id and existing_session_id != session.session_id:
                logger.info(
                    "Runtime %s reconnected with session %s (replacing %s)",
                    session.runtime_id,
                    session.session_id,
                    existing_session_id,
                )
                self._internal_remove_session(existing_session_id, reason="superseded_by_reconnect")

            self._sessions[session.session_id] = session
            self._runtime_index[session.runtime_id] = session.session_id

            # Index all supported models
            for model in session.supported_models:
                self._model_index.setdefault(model, set()).add(session.session_id)

            session.state = SessionState.ACTIVE
            logger.info(
                "Worker session registered: id=%s, node=%s, models=%s",
                session.session_id,
                session.runtime_name,
                session.supported_models,
            )

    def get_session(self, session_id: str) -> Optional[WorkerSession]:
        """Returns WorkerSession by session_id, or None if not found."""
        return self._sessions.get(session_id)

    def get_session_by_runtime(self, runtime_id: str) -> Optional[WorkerSession]:
        """Returns WorkerSession by runtime_id, or None if not found."""
        session_id = self._runtime_index.get(runtime_id)
        return self._sessions.get(session_id) if session_id else None

    def get_worker_count(self) -> int:
        """Returns the number of active/registered connected worker sessions."""
        return len(
            [
                s
                for s in self._sessions.values()
                if s.state in (SessionState.ACTIVE, SessionState.REGISTERED)
            ]
        )

    def get_available_models(self) -> List[str]:
        """Returns a sorted list of all model names currently available in the mesh."""
        return sorted(self._model_index.keys())

    async def remove_session(
        self, session_id: str, reason: str = "disconnected", close_ws: bool = True
    ) -> Optional[WorkerSession]:
        """
        Removes a session from active routing, cleans model index, and closes WebSocket.
        """
        async with self._get_lock():
            return await self._internal_remove_session_async(session_id, reason, close_ws)

    def _internal_remove_session(
        self, session_id: str, reason: str = "disconnected"
    ) -> Optional[WorkerSession]:
        """Internal synchronous index cleanup."""
        session = self._sessions.pop(session_id, None)
        if not session:
            return None

        # Clean runtime index
        if self._runtime_index.get(session.runtime_id) == session_id:
            self._runtime_index.pop(session.runtime_id, None)

        # Clean model index
        for model in session.supported_models:
            if model in self._model_index:
                self._model_index[model].discard(session_id)
                if not self._model_index[model]:
                    del self._model_index[model]

        if reason in ("heartbeat_timeout", "evicted"):
            session.state = SessionState.EVICTED
        else:
            session.state = SessionState.DISCONNECTED

        return session

    async def _internal_remove_session_async(
        self, session_id: str, reason: str = "disconnected", close_ws: bool = True
    ) -> Optional[WorkerSession]:
        """Internal asynchronous cleanup with WebSocket closure and eviction callback."""
        session = self._internal_remove_session(session_id, reason)
        if not session:
            return None

        if close_ws and session.websocket:
            try:
                # Safe close with 2.0s bounded timeout to prevent hanging on dropped TCP sockets
                await asyncio.wait_for(
                    session.websocket.close(
                        code=1001 if reason == "heartbeat_timeout" else 1000,
                        reason=reason,
                    ),
                    timeout=2.0,
                )
            except Exception as e:
                logger.debug("Failed closing WebSocket for session %s: %s", session_id, e)

        if self.on_session_evicted:
            try:
                res = self.on_session_evicted(session)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                logger.error("Error in on_session_evicted callback for %s: %s", session_id, e)

        logger.info("Worker session removed: %s (reason: %s)", session_id, reason)
        return session

    def list_active_workers(self) -> List[WorkerSession]:
        """Returns all currently registered active worker sessions."""
        return [
            s
            for s in self._sessions.values()
            if s.state in (SessionState.ACTIVE, SessionState.REGISTERED)
        ]

    def get_workers_for_model(self, model_name: str) -> List[WorkerSession]:
        """
        Returns all active worker sessions advertising the requested model.

        Supports exact match and normalized tag match (e.g. 'llama3' <-> 'llama3:latest').
        """
        session_ids = self._model_index.get(model_name)
        if not session_ids:
            # Fallback 1: if model_name lacks tag, try with :latest
            if ":" not in model_name:
                session_ids = self._model_index.get(f"{model_name}:latest")
            # Fallback 2: if model_name has tag :latest, try without tag
            elif model_name.endswith(":latest"):
                base_name = model_name[:-7]
                session_ids = self._model_index.get(base_name)

        if not session_ids:
            return []

        active_workers: List[WorkerSession] = []
        for sid in session_ids:
            session = self._sessions.get(sid)
            if session and session.state == SessionState.ACTIVE:
                active_workers.append(session)
        return active_workers

    async def update_heartbeat(
        self,
        session_id: str,
        metrics: Optional[Dict[str, Any]] = None,
        active_jobs: Optional[int] = None,
    ) -> bool:
        """
        Updates session's last heartbeat timestamp and reports hardware metrics.

        Returns:
            True if session updated, False if session not found.
        """
        session = self.get_session(session_id)
        if not session:
            logger.warning("Heartbeat update ignored: session %s not found", session_id)
            return False

        session.last_heartbeat = time.time()
        if metrics is not None:
            session.metrics = metrics
        current_in_flight = len(session.in_flight_jobs)
        reported = active_jobs if active_jobs is not None else 0
        session.active_jobs = max(current_in_flight, reported)
        return True

    def mark_job_started(self, session_id: str, job_id: str) -> bool:
        """Tracks beginning of job execution on worker session."""
        session = self.get_session(session_id)
        if not session:
            return False
        session.active_jobs += 1
        session.in_flight_jobs.add(job_id)
        return True

    def mark_job_completed(self, session_id: str, job_id: str) -> None:
        """Cleans up completed or cancelled job from worker session."""
        session = self.get_session(session_id)
        if session:
            session.active_jobs = max(0, session.active_jobs - 1)
            session.in_flight_jobs.discard(job_id)

    async def reap_expired_sessions(self, now: Optional[float] = None) -> List[WorkerSession]:
        """
        Sweeps and evicts all worker sessions that have not pulsed heartbeats within deadline.

        Returns:
            List of evicted WorkerSession instances.
        """
        current_time = now if now is not None else time.time()
        expired_sessions: List[WorkerSession] = []

        # Identify expired sessions without holding lock
        for session in list(self._sessions.values()):
            silence_duration = current_time - session.last_heartbeat
            if silence_duration > self.heartbeat_timeout_seconds:
                expired_sessions.append(session)

        evicted: List[WorkerSession] = []
        for session in expired_sessions:
            silence_duration = current_time - session.last_heartbeat
            logger.warning(
                "Evicting silent worker session %s (%s): silent for %.1fs (> %.1fs deadline)",
                session.session_id,
                session.runtime_name,
                silence_duration,
                self.heartbeat_timeout_seconds,
            )
            res = await self.remove_session(
                session.session_id, reason="heartbeat_timeout", close_ws=True
            )
            if res:
                evicted.append(res)

        return evicted

    async def reap_stale_workers(self, timeout_seconds: Optional[float] = None) -> List[str]:
        """
        Evicts workers silent longer than timeout_seconds.

        Returns list of evicted session_ids.
        """
        deadline = (
            timeout_seconds if timeout_seconds is not None else self.heartbeat_timeout_seconds
        )
        now = time.time()
        stale_sessions: List[WorkerSession] = []

        for session in list(self._sessions.values()):
            if (now - session.last_heartbeat) > deadline:
                stale_sessions.append(session)

        evicted_ids: List[str] = []
        for session in stale_sessions:
            res = await self.remove_session(
                session.session_id, reason="heartbeat_timeout", close_ws=True
            )
            if res:
                evicted_ids.append(res.session_id)

        return evicted_ids

    async def close_all_sessions(
        self, reason: str = "Gateway shutdown", close_code: int = 1001
    ) -> None:
        """Closes all active reverse tunnel sessions cleanly on server shutdown."""
        async with self._get_lock():
            sessions = list(self._sessions.values())
            self._sessions.clear()
            self._model_index.clear()
            self._runtime_index.clear()

        for s in sessions:
            if s.websocket:
                try:
                    await asyncio.wait_for(
                        s.websocket.close(code=close_code, reason=reason),
                        timeout=1.0,
                    )
                except Exception:
                    pass

    async def start_watchdog(self) -> None:
        """Starts the background heartbeat eviction watchdog loop."""
        if self._watchdog_task and not self._watchdog_task.done():
            return
        self._is_running = True
        self._watchdog_task = asyncio.create_task(self._watchdog_loop())
        logger.info(
            "Worker registry watchdog started (interval=%.1fs, timeout=%.1fs)",
            self.reaper_interval_seconds,
            self.heartbeat_timeout_seconds,
        )

    async def stop_watchdog(self) -> None:
        """Stops the background watchdog loop gracefully."""
        self._is_running = False
        if self._watchdog_task:
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
            self._watchdog_task = None
            logger.info("Worker registry watchdog stopped.")

    async def _watchdog_loop(self) -> None:
        """Continuous periodic watchdog reaper loop."""
        while self._is_running:
            try:
                await asyncio.sleep(self.reaper_interval_seconds)
                if not self._is_running:
                    break
                await self.reap_expired_sessions()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Unexpected error in watchdog reaper loop: %s", e)

    def get_health_summary(self) -> Dict[str, Any]:
        """Provides status dictionary for /healthz and /readyz probes."""
        active = self.list_active_workers()
        return {
            "status": "ok" if len(active) > 0 else "healthy",
            "workers_connected": len(active),
            "models_available": sorted(self._model_index.keys()),
        }
