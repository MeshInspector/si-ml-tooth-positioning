from __future__ import annotations

import base64
import json
import logging
import os
import uuid
from typing import Any, Mapping

from .schemas import ClientInputError


def _configure_logging() -> None:
    """
    On AWS Lambda Python runtime, `logging.basicConfig()` is a no-op because the
    runtime pre-installs a handler on the root logger before user code runs, and
    basicConfig silently skips if handlers already exist. Default level is WARNING
    on older runtimes, INFO on 3.12+, but we set explicitly for determinism.
    """
    level = getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)
    for handler in root.handlers:
        handler.setLevel(level)


_configure_logging()

_record_factory = logging.getLogRecordFactory()


def _add_log_fields(*args, **kwargs):
    record = _record_factory(*args, **kwargs)
    record.__dict__["service.name"] = os.environ.get("SERVICE_NAME")
    record.environment = os.environ.get("ENVIRONMENT")
    return record


logging.setLogRecordFactory(_add_log_fields)
logger = logging.getLogger(__name__)

# Import after logging is configured: service intentionally preloads the model
# and emits model_loaded during module import / Lambda cold start.
from .service import RequestLogContext, run_inference_request  # noqa: E402


def _error_response(error_type: str, message: str) -> dict[str, Any]:
    return {"error": {"type": error_type, "message": message}}


def _parse_event_payload(event: Any) -> Mapping[str, Any]:
    if not isinstance(event, Mapping):
        raise ClientInputError(f"Lambda event must be object, got {type(event)}")

    if "body" not in event:
        return event

    body = event.get("body")
    if body is None:
        raise ClientInputError("event.body is null.")

    if isinstance(body, Mapping):
        return body

    if isinstance(body, (bytes, bytearray)):
        body_text = bytes(body).decode("utf-8")
        return json.loads(body_text)

    if not isinstance(body, str):
        raise ClientInputError(f"event.body must be string/object, got {type(body)}")

    is_body_base64 = bool(event.get("isBase64Encoded", False))
    if is_body_base64:
        try:
            decoded = base64.b64decode(body, validate=True).decode("utf-8")
        except Exception as exc:
            raise ClientInputError(f"event.body base64 decode failed: {exc}") from exc
        return json.loads(decoded)

    return json.loads(body)


def _request_id_from_context(context: Any) -> str:
    raw = getattr(context, "aws_request_id", None)
    text = str(raw).strip() if raw is not None else ""
    return text or str(uuid.uuid4())


def _best_effort_locked_teeth(payload: Any) -> list[int]:
    if not isinstance(payload, Mapping):
        return []
    raw = payload.get("locked_teeth")
    if raw is None or not isinstance(raw, list):
        return []
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            out.append(int(item))
        elif isinstance(item, str):
            text = item.strip()
            if text.isdigit():
                out.append(int(text))
    return sorted(set(out))


def _case_id(payload: Mapping[str, Any]) -> Any:
    metadata = payload.get("metadata")
    return payload.get("case_id") or (metadata.get("case_id") if isinstance(metadata, dict) else None)


def _request_start_event(request_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    event: dict[str, Any] = {
        "event": "request_start",
        "request_id": request_id,
        "request_keys": sorted(str(key) for key in payload.keys()),
    }
    case_id = _case_id(payload)
    if case_id:
        event["case_id"] = case_id
    if "metadata" in payload:
        event["metadata"] = payload["metadata"]
    if "locked_teeth" in payload:
        event["locked_teeth_requested"] = _best_effort_locked_teeth(payload)
    if "zip_bytes_b64" in payload:
        event["zip_bytes_b64_len"] = len(str(payload["zip_bytes_b64"]))
    return event


def _log_client_error(
    *,
    request_id: str,
    field: str,
    reason: str,
    value: Any | None = None,
    message: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "event": "client_input_error",
        "request_id": request_id,
        "field": field,
        "reason": reason,
    }
    if value is not None:
        payload["value"] = value
    if message is not None:
        payload["message"] = message
    logger.warning(json.dumps(payload))


def handler(event: Any, context: Any) -> dict[str, Any]:
    request_id = _request_id_from_context(context)
    case_id = None
    try:
        request_payload = _parse_event_payload(event)
        start_event = _request_start_event(request_id, request_payload)
        case_id = start_event.get("case_id")
        logger.info(json.dumps(start_event))

        case_json = run_inference_request(
            request_payload,
            log_context=RequestLogContext(request_id=request_id),
        )
        return case_json
    except ClientInputError as exc:
        message = str(exc)
        field = "request"
        reason = exc.__class__.__name__
        value = None
        if "locked_teeth" in message:
            field = "locked_teeth"
            reason = "invalid_tooth_label"
        elif "bases.json" in message:
            field = "bases.json"
            reason = "missing_required_file"
        _log_client_error(
            request_id=request_id,
            field=field,
            reason=reason,
            value=value,
            message=message,
        )
        return _error_response(exc.__class__.__name__, str(exc))
    except json.JSONDecodeError as exc:
        _log_client_error(
            request_id=request_id,
            field="body",
            reason="JSONDecodeError",
            message=str(exc),
        )
        return _error_response("JSONDecodeError", str(exc))
    except Exception as exc:
        logger.error(
            json.dumps(
                {
                    "event": "server_error",
                    "request_id": request_id,
                    "case_id": case_id,
                    "type": exc.__class__.__name__,
                    "message": str(exc),
                }
            ),
            exc_info=True,
        )
        return _error_response(exc.__class__.__name__, str(exc))
