"""utils/responses.py - Standardised JSON response helpers."""

from fastapi.responses import JSONResponse


def ok(data: dict) -> JSONResponse:
    return JSONResponse(content={"status": "success", **data})


def error(msg: str, code: int = 400) -> JSONResponse:
    return JSONResponse(status_code=code, content={"status": "error", "detail": msg})
