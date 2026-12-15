from __future__ import annotations

import base64
import json
import logging
import os
from typing import Any, Mapping

from .schemas import ClientInputError
from .service import run_inference_request


def _configure_logging() -> None:
    """
    On AWS Lambda Python runtime, `logging.basicConfig()` is a no-op because the
    runtime pre-installs a handler on the root logger before user code runs, and
    basicConfig silently skips if handlers already exist. Default level is WARNING
    on older runtimes, INFO on 3.12+ — but we set explicitly for determinism.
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


def _error_response(error_type: str, message: str) -> dict[str, Any]:
    return {"error": {"type": error_type, "message": message}}


def _case_id(payload: Mapping[str, Any]) -> Any:
    metadata = payload.get("metadata")
    return payload.get("case_id") or (metadata.get("case_id") if isinstance(metadata, dict) else None)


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


def handler(event: Any, context: Any) -> dict[str, Any]:
    _ = context
    case_id = None
    try:
        request_payload = _parse_event_payload(event)
        case_id = _case_id(request_payload)
        logger.info(json.dumps({"event": "request_start", "case_id": case_id, "metadata": request_payload.get("metadata", {})}))

        case_json = run_inference_request(request_payload)
        teeth_count = len(case_json.get("teeth", {}))
        logger.info(json.dumps({"event": "request_done", "teeth_count": teeth_count}))
        return case_json
    except ClientInputError as exc:
        logger.warning(
            json.dumps(
                {"event": "client_error", "type": exc.__class__.__name__, "message": str(exc)}
            )
        )
        return _error_response(exc.__class__.__name__, str(exc))
    except json.JSONDecodeError as exc:
        logger.warning(
            json.dumps({"event": "client_error", "type": "JSONDecodeError", "message": str(exc)})
        )
        return _error_response("JSONDecodeError", str(exc))
    except Exception as exc:
        logger.error(
            json.dumps(
                {"event": "server_error", "case_id": case_id, "type": exc.__class__.__name__, "message": str(exc)}
            ),
            exc_info=True,
        )
        return _error_response(exc.__class__.__name__, str(exc))
