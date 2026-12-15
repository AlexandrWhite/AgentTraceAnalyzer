#!/usr/bin/env python3
"""FastAPI app for viewing raw traces and running TraceProbe structural labeling.

A user drops a raw trace such as ``django__django-13279.json`` into the web UI.
The app saves it, runs the TraceProbe Insight pipeline (the same logic as
``artifact/experiments/analyze/run_insight.py``) and writes a labeled result
next to it: ``django__django-13279__opencode_gpt.json``.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Allow importing traceprobe from D:/CodeProjects/LayaAnalysis/artifact
WORKSPACE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = WORKSPACE_ROOT.parent
ARTIFACT_ROOT = PROJECT_ROOT / "artifact"

if str(ARTIFACT_ROOT) not in sys.path:
    sys.path.insert(0, str(ARTIFACT_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.analyze.run_insight import (  # noqa: E402
    AGENT_TOOL_CAPS,
    analyze_trajectory,
)

STATIC_DIR = WORKSPACE_ROOT / "static"
UPLOAD_DIR = WORKSPACE_ROOT / "uploads"
LABELED_DIR = WORKSPACE_ROOT / "labeled"

app = FastAPI(title="Trace Analyzer", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

AGENTS = tuple(AGENT_TOOL_CAPS.keys()) + ("unknown",)
AGENT_HINTS = {
    "claude_code": ("claude_code", "claude-code", "claude"),
    "codex": ("codex",),
    "opencode_gpt": ("opencode_gpt", "opencode-gpt"),
    "opencode_glm": ("opencode_glm", "opencode-glm"),
    "opencode_opus": ("opencode_opus", "opencode-opus"),
}


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@app.get("/api/agents")
async def agents() -> JSONResponse:
    return JSONResponse({"agents": list(AGENTS), "default": "opencode_gpt"})


def _instance_id_from_filename(filename: str) -> str:
    name = filename.strip()
    for ext in (".jsonl", ".json"):
        if name.lower().endswith(ext):
            name = name[:-len(ext)]
            break
    # Remove an existing __agent suffix ONLY when it is a known agent name.
    # django__django-13279.json must remain django__django-13279.
    for agent in AGENTS:
        suffix = "__" + agent
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    return name or "trace"


def _guess_agent(parsed: dict, original_name: str, hint: str | None) -> str:
    if hint and hint in AGENTS:
        return hint

    haystacks: list[str] = [str(original_name)]
    if isinstance(parsed, dict):
        info = parsed.get("info")
        if isinstance(info, dict):
            for key in ("directory", "title", "id", "slug"):
                if info.get(key):
                    haystacks.append(str(info[key]))
        md = parsed.get("metadata")
        if isinstance(md, dict):
            for key in ("agent", "agent_name", "generator", "generator_name", "model", "model_id"):
                if md.get(key):
                    haystacks.append(str(md[key]))
        for key in ("agent", "agent_name", "generator", "generator_name"):
            if parsed.get(key):
                haystacks.append(str(parsed[key]))
        # model breakdown from step metadata when available
        for msg in (parsed.get("messages") or [])[:3]:
            if not isinstance(msg, dict):
                continue
            info = msg.get("info")
            if isinstance(info, dict):
                for key in ("modelID", "model", "providerID", "agent"):
                    if info.get(key):
                        haystacks.append(str(info[key]))

    blob = " ".join(haystacks).lower()
    for agent, needles in AGENT_HINTS.items():
        for needle in needles:
            if needle.lower() in blob:
                return agent

    # Last resort: look at model name
    if "gpt" in blob:
        return "opencode_gpt"
    if "glm" in blob:
        return "opencode_glm"
    if "opus" in blob or "claude" in blob:
        return "opencode_opus"
    return "unknown"


def _safe_output_name(instance_id: str, agent: str) -> str:
    # Windows-safe filename
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", instance_id).strip(" .") or "trace"
    return f"{cleaned}__{agent}.json"


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    agent_hint: str | None = Form(default=None),
) -> JSONResponse:
    original_name = Path(file.filename or "trace.json").name
    suffix = Path(original_name).suffix.lower()

    if suffix not in (".json", ".jsonl"):
        return JSONResponse(
            {"error": "Поддерживаются только файлы .json и .jsonl"},
            status_code=400,
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    LABELED_DIR.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="trace_", dir=str(UPLOAD_DIR)))
    raw_path = tmp_dir / original_name

    try:
        with raw_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)

        try:
            raw_text = raw_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            return JSONResponse(
                {"error": f"Не удалось разобрать JSON: {exc}"},
                status_code=400,
            )

        agent = _guess_agent(parsed, original_name, agent_hint)
        instance_id = _instance_id_from_filename(original_name)
        output_name = _safe_output_name(instance_id, agent)
        output_path = LABELED_DIR / output_name

        # Run TraceProbe Insight analysis in a worker thread so the event loop
        # stays responsive (analysis is mostly CPU-bound and can take seconds).
        import asyncio
        from concurrent.futures import ThreadPoolExecutor

        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = await loop.run_in_executor(
                pool, analyze_trajectory, agent, instance_id, raw_path
            )

        if "error" in result:
            return JSONResponse({"error": result["error"], "agent": agent}, status_code=422)

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, default=str)

        return JSONResponse({
            "status": "ok",
            "original_name": original_name,
            "raw_path": str(raw_path),
            "output_name": output_name,
            "output_path": str(output_path),
            "download_url": f"/api/download/{output_name}",
            "agent": agent,
            "result": result,
        })
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return JSONResponse(
            {"error": f"Ошибка анализа: {exc}"},
            status_code=500,
        )
    finally:
        await file.close()
        # Keep the uploaded raw trace in uploads/trace_* for traceability;
        # do not delete tmp_dir here.


@app.get("/api/download/{filename}")
async def download(filename: str) -> FileResponse:
    path = LABELED_DIR / Path(filename).name
    if not path.is_file():
        return JSONResponse({"error": "Файл не найден"}, status_code=404)
    return FileResponse(path, media_type="application/json", filename=filename)


@app.get("/api/health")
async def health() -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "artifact_root": str(ARTIFACT_ROOT),
        "agents": list(AGENTS),
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
