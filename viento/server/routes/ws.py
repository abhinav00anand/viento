"""
WebSocket Reverse Tunnel Route (/ws/runtime) for Viento Server Gateway.

Handles outbound reverse tunnel connections from edge workers, executing the
canonical 5-step Wire Protocol 1.0 handshake, directional monotonic sequence
enforcement, keepalive heartbeat responses, job event dispatching, and clean
session lifecycle management.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
import uuid
from typing import Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import SecretStr

from viento.protocol.envelope import (
    FrameType,
    HeartbeatAckPayload,
    HeartbeatPayload,
    HelloPayload,
    ProtocolEnvelope,
    RegisterAckPayload,
    RegisterPayload,
    SessionReadyPayload,
    WelcomePayload,
)
from viento.server.registry import WorkerSession

logger = logging.getLogger("viento.server.routes.ws")

router = APIRouter()

# WebSocket Custom Close Codes
WS_CLOSE_NORMAL = 1000
WS_CLOSE_GOING_AWAY = 1001
WS_CLOSE_PROTOCOL_VIOLATION = 4001
WS_CLOSE_SEQUENCE_ERROR = 4002
WS_CLOSE_AUTH_FAILED = 4003
WS_CLOSE_HEARTBEAT_TIMEOUT = 4004


@router.websocket("/ws/runtime")
async def runtime_reverse_tunnel(websocket: WebSocket) -> None:
    """
    Accepts incoming reverse tunnel connections from edge workers.
    Executes the canonical 5-step handshake:
      Step 1 (Worker -> Server): HELLO
      Step 2 (Server -> Worker): WELCOME (sequence 0 on new session)
      Step 3 (Worker -> Server): REGISTER
      Step 4 (Server -> Worker): REGISTER_ACK (sequence 1)
      Step 5 (Server -> Worker): SESSION_READY (sequence 2, ephemeral API key)
    Then transitions into the steady-state keepalive and job execution loop.
    """
    await websocket.accept()

    app_state = websocket.app.state
    config = getattr(app_state, "config", None)
    registry = getattr(app_state, "registry", None)
    auth_store = getattr(app_state, "auth_store", None)
    dispatcher = getattr(app_state, "dispatcher", None)

    # Defaults if not configured
    heartbeat_interval = getattr(config, "heartbeat_interval_seconds", 15.0) if config else 15.0
    token_ttl = getattr(config, "token_ttl_seconds", 3600) if config else 3600

    session_id: Optional[str] = None
    ephemeral_api_key: Optional[str] = None
    worker_session: Optional[WorkerSession] = None
    seq_outgoing = 0
    expected_incoming = 0

    try:
        # Step 1: Receive and Validate HELLO Frame
        try:
            raw_hello = await asyncio.wait_for(websocket.receive_text(), timeout=10.0)
            env_hello = ProtocolEnvelope.from_json(raw_hello)
        except asyncio.TimeoutError:
            logger.warning("Worker handshake timed out awaiting HELLO frame.")
            await websocket.close(
                code=WS_CLOSE_PROTOCOL_VIOLATION, reason="Handshake timeout on HELLO"
            )
            return
        except Exception as e:
            logger.warning("Worker sent malformed HELLO frame: %s", e)
            await websocket.close(
                code=WS_CLOSE_PROTOCOL_VIOLATION, reason="Malformed HELLO envelope"
            )
            return

        if env_hello.type != FrameType.HELLO:
            logger.warning("Expected HELLO frame, received: %s", env_hello.type)
            await websocket.close(code=WS_CLOSE_PROTOCOL_VIOLATION, reason="Expected HELLO frame")
            return

        if env_hello.sequence != 0:
            logger.warning("HELLO frame sequence must be 0 (got %d)", env_hello.sequence)
            await websocket.close(
                code=WS_CLOSE_PROTOCOL_VIOLATION, reason="HELLO sequence must be 0"
            )
            return

        hello_payload = HelloPayload.model_validate(env_hello.payload)

        # Protocol version verification
        if not hello_payload.version.startswith("1."):
            logger.warning(
                "Incompatible protocol version '%s' from runtime '%s'",
                hello_payload.version,
                hello_payload.runtime_id,
            )
            await websocket.close(
                code=WS_CLOSE_PROTOCOL_VIOLATION, reason="Incompatible protocol version"
            )
            return

        # Bootstrap authentication verification
        configured_bootstrap_key = getattr(config, "bootstrap_key", None) if config else None
        expected_secret = (
            configured_bootstrap_key.get_secret_value()
            if isinstance(configured_bootstrap_key, SecretStr)
            else (str(configured_bootstrap_key) if configured_bootstrap_key else None)
        )
        provided_secret = (
            hello_payload.auth_key.get_secret_value()
            if isinstance(hello_payload.auth_key, SecretStr)
            else (str(hello_payload.auth_key) if hello_payload.auth_key else None)
        )

        if expected_secret:
            # Cluster requires bootstrap authentication key
            if not provided_secret or not secrets.compare_digest(provided_secret, expected_secret):
                logger.warning(
                    "Worker '%s' rejected: invalid bootstrap auth key", hello_payload.runtime_id
                )
                await websocket.close(code=WS_CLOSE_AUTH_FAILED, reason="Invalid bootstrap key")
                return
        else:
            # Cluster has no bootstrap key configured (open/dev mode)
            # If worker provides an unexpected unauthorized key, reject
            if provided_secret:
                logger.warning(
                    "Worker '%s' rejected: provided unexpected bootstrap key when none configured",
                    hello_payload.runtime_id,
                )
                await websocket.close(code=WS_CLOSE_AUTH_FAILED, reason="Invalid bootstrap key")
                return

        # Check session resumption vs new session
        requested_session_id = hello_payload.session_id
        resumed_session = None
        if requested_session_id and registry:
            resumed_session = registry.get_session(requested_session_id)

        if resumed_session:
            session_id = requested_session_id
            seq_outgoing = resumed_session.seq_outgoing
            expected_incoming = resumed_session.seq_incoming
            logger.info(
                "Resuming existing session '%s' for runtime '%s'",
                session_id,
                hello_payload.runtime_id,
            )
        else:
            session_id = f"vnt_sess_{uuid.uuid4().hex[:12]}"
            seq_outgoing = 0  # Invariant: Must start at 0 for new sessions
            expected_incoming = 1  # HELLO was frame 0

        # Step 2: Send WELCOME Frame (Sequence MUST be 0 for new session)
        welcome_payload = WelcomePayload(
            session_id=session_id,
            status="connected",
            assigned_at=time.time(),
            heartbeat_interval=float(heartbeat_interval),
        )
        welcome_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.WELCOME,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=seq_outgoing,
            timestamp=time.time(),
            session_id=session_id,
            payload=welcome_payload.model_dump(),
        )
        await websocket.send_text(welcome_env.to_json())
        seq_outgoing += 1

        # Step 3: Receive and Validate REGISTER Frame
        try:
            raw_reg = await asyncio.wait_for(websocket.receive_text(), timeout=10.0)
            env_reg = ProtocolEnvelope.from_json(raw_reg)
        except asyncio.TimeoutError:
            logger.warning("Worker '%s' timed out awaiting REGISTER frame.", session_id)
            await websocket.close(
                code=WS_CLOSE_PROTOCOL_VIOLATION, reason="Handshake timeout on REGISTER"
            )
            return
        except Exception as e:
            logger.warning("Worker sent malformed REGISTER frame: %s", e)
            await websocket.close(
                code=WS_CLOSE_PROTOCOL_VIOLATION, reason="Malformed REGISTER envelope"
            )
            return

        if env_reg.type != FrameType.REGISTER:
            logger.warning("Expected REGISTER frame, received: %s", env_reg.type)
            await websocket.close(
                code=WS_CLOSE_PROTOCOL_VIOLATION, reason="Expected REGISTER frame"
            )
            return

        if env_reg.sequence != expected_incoming:
            logger.warning(
                "Sequence mismatch on REGISTER for session '%s': got %d, expected %d",
                session_id,
                env_reg.sequence,
                expected_incoming,
            )
            await websocket.close(code=WS_CLOSE_SEQUENCE_ERROR, reason="Sequence gap on REGISTER")
            return
        expected_incoming += 1

        reg_payload = RegisterPayload.model_validate(env_reg.payload)
        registered_models = reg_payload.supported_models or [m.name for m in reg_payload.models]

        # Step 4: Send REGISTER_ACK Frame
        reg_ack_payload = RegisterAckPayload(
            status="registered",
            registered_models=registered_models,
        )
        reg_ack_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.REGISTER_ACK,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=seq_outgoing,
            timestamp=time.time(),
            session_id=session_id,
            payload=reg_ack_payload.model_dump(),
        )
        await websocket.send_text(reg_ack_env.to_json())
        seq_outgoing += 1

        # Step 5: Send SESSION_READY Frame with Ephemeral API Key
        ephemeral_api_key = f"vnt_tmp_{uuid.uuid4().hex}"
        key_expires_at = time.time() + float(token_ttl)

        session_ready_payload = SessionReadyPayload(
            session_id=session_id,
            api_key=SecretStr(ephemeral_api_key),
            expires_at=key_expires_at,
            ttl_seconds=int(token_ttl),
        )
        session_ready_env = ProtocolEnvelope(
            version="1.0",
            type=FrameType.SESSION_READY,
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            sequence=seq_outgoing,
            timestamp=time.time(),
            session_id=session_id,
            payload=session_ready_payload.model_dump(),
        )
        await websocket.send_text(session_ready_env.to_json())
        seq_outgoing += 1

        # Register ephemeral key in auth store if available
        if auth_store and hasattr(auth_store, "register_token"):
            auth_store.register_token(
                token=ephemeral_api_key,
                session_id=session_id,
                expires_at=key_expires_at,
                runtime_id=hello_payload.runtime_id,
            )

        # Register worker in registry
        max_concurrency = max([m.max_concurrency for m in reg_payload.models], default=4)
        if registry and hasattr(registry, "register_session"):
            worker_session = WorkerSession(
                session_id=session_id,
                runtime_id=hello_payload.runtime_id,
                runtime_name=reg_payload.runtime_name,
                websocket=websocket,
                hardware=reg_payload.hardware,
                models=reg_payload.models,
                supported_models=registered_models,
                connected_at=time.time(),
                last_heartbeat=time.time(),
                active_jobs=0,
                max_concurrency=max_concurrency,
                api_key=ephemeral_api_key,
                expires_at=key_expires_at,
                seq_incoming=expected_incoming,
                seq_outgoing=seq_outgoing,
            )
            await registry.register_session(worker_session)
            logger.info(
                "Worker node '%s' registered successfully. Session: '%s', Models: %s",
                reg_payload.runtime_name,
                session_id,
                registered_models,
            )

        # Steady-State Reverse Tunnel Frame Loop
        while True:
            raw_frame = await websocket.receive_text()
            envelope = ProtocolEnvelope.from_json(raw_frame)

            # Monotonic sequence enforcement
            curr_incoming = (
                worker_session.seq_incoming if worker_session is not None else expected_incoming
            )
            if envelope.sequence != curr_incoming:
                if envelope.sequence < curr_incoming:
                    logger.warning(
                        "Duplicate frame sequence %d received for session '%s' (expected %d). Ignoring.",
                        envelope.sequence,
                        session_id,
                        curr_incoming,
                    )
                    continue
                else:
                    logger.error(
                        "Sequence gap detected for session '%s': got %d, expected %d. Terminating connection.",
                        session_id,
                        envelope.sequence,
                        curr_incoming,
                    )
                    await websocket.close(
                        code=WS_CLOSE_PROTOCOL_VIOLATION, reason="Sequence gap detected"
                    )
                    break

            if worker_session is not None:
                worker_session.seq_incoming += 1
            expected_incoming += 1

            # Dispatch by FrameType
            msg_type = envelope.type

            if msg_type == FrameType.HEARTBEAT:
                hb_payload = HeartbeatPayload.model_validate(envelope.payload)
                if registry and hasattr(registry, "update_heartbeat"):
                    await registry.update_heartbeat(
                        session_id=session_id,
                        metrics=hb_payload.metrics,
                        active_jobs=hb_payload.active_jobs,
                    )
                # Emit HEARTBEAT_ACK
                ack_env = ProtocolEnvelope(
                    version="1.0",
                    type=FrameType.HEARTBEAT_ACK,
                    message_id=f"msg_{uuid.uuid4().hex[:8]}",
                    payload=HeartbeatAckPayload(timestamp=time.time()).model_dump(),
                )
                if worker_session is not None:
                    await worker_session.send_envelope(ack_env)
                else:
                    ack_env.sequence = seq_outgoing
                    ack_env.session_id = session_id
                    await websocket.send_text(ack_env.to_json())
                    seq_outgoing += 1

            elif msg_type in (
                FrameType.JOB_ACK,
                FrameType.TOKEN_CHUNK,
                FrameType.JOB_COMPLETE,
                FrameType.JOB_ERROR,
                FrameType.EMBEDDING_RESPONSE,
                FrameType.CANCEL_ACK,
            ):
                if dispatcher:
                    if hasattr(dispatcher, "on_frame"):
                        dispatcher.on_frame(envelope)
                    elif msg_type == FrameType.JOB_ACK and hasattr(dispatcher, "on_job_ack"):
                        dispatcher.on_job_ack(envelope.job_id, envelope)
                    elif msg_type == FrameType.TOKEN_CHUNK and hasattr(
                        dispatcher, "on_token_chunk"
                    ):
                        dispatcher.on_token_chunk(envelope.job_id, envelope)
                    elif msg_type == FrameType.JOB_COMPLETE and hasattr(
                        dispatcher, "on_job_complete"
                    ):
                        dispatcher.on_job_complete(envelope.job_id, envelope)
                    elif msg_type == FrameType.JOB_ERROR and hasattr(dispatcher, "on_job_error"):
                        dispatcher.on_job_error(envelope.job_id, envelope)
                    elif msg_type == FrameType.EMBEDDING_RESPONSE and hasattr(
                        dispatcher, "on_embedding_response"
                    ):
                        dispatcher.on_embedding_response(envelope.job_id, envelope)
                    elif msg_type == FrameType.CANCEL_ACK and hasattr(dispatcher, "on_cancel_ack"):
                        dispatcher.on_cancel_ack(envelope.job_id, envelope)

            elif msg_type == FrameType.DISCONNECT:
                logger.info("Worker '%s' requested clean disconnect.", session_id)
                break

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected for session '%s'.", session_id)
    except Exception as e:
        logger.error("Unexpected error in reverse tunnel loop for session '%s': %s", session_id, e)
    finally:
        # Clean Session Deregistration & Resource Cleanup
        if session_id:
            if registry and hasattr(registry, "remove_session"):
                await registry.remove_session(session_id, reason="disconnected", close_ws=False)
                logger.info("Session '%s' removed from active worker registry.", session_id)

            if auth_store and hasattr(auth_store, "revoke_session"):
                await auth_store.revoke_session(session_id)

            if dispatcher and hasattr(dispatcher, "on_worker_disconnected"):
                dispatcher.on_worker_disconnected(session_id)
