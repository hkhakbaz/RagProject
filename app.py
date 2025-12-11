"""
FastAPI backend برای RAG دو حالته (ساده / تحلیلی)
- / -> صفحه وب (فرانت ساده)
- POST /api/query -> پرسش از سیستم RAG
"""

import os
import sys
import io
from functools import lru_cache

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from rag_dual_mode import DualModeRAG


# تنظیم UTF-8 برای کنسول ویندوز
if sys.platform == "win32":
    try:
        os.system("chcp 65001 >nul 2>&1")
    except Exception:
        pass
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
        )
    if hasattr(sys.stderr, "buffer"):
        sys.stderr = io.TextIOWrapper(
            sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True
        )


app = FastAPI(title="RAG Dual Mode API")

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")


class QueryRequest(BaseModel):
    question: str
    mode: str = "simple"  # "simple" یا "analytical"


@lru_cache(maxsize=2)
def get_rag(mode: str) -> DualModeRAG:
    """
    ایجاد / کش کردن نمونه RAG برای هر حالت.
    فرض: vector store قبلاً در dual_mode_db ساخته شده است (مثلاً با اجرای rag_dual_mode.py).
    """
    mode = mode.lower()
    if mode not in ("simple", "analytical"):
        mode = "simple"

    rag = DualModeRAG(mode=mode)
    # بارگذاری vector store ساخته‌شده از قبل
    rag.load_vectorstore("./dual_mode_db")
    if mode == "analytical":
        rag.setup_qa_chain()
    return rag


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/query")
async def api_query(payload: QueryRequest):
    question = (payload.question or "").strip()
    mode = (payload.mode or "simple").lower()

    if not question:
        return JSONResponse(
            status_code=400, content={"error": "سوال خالی است."}
        )

    try:
        rag = get_rag(mode)
    except ValueError as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)},
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"خطا در مقداردهی سیستم: {e}"},
        )

    try:
        result = rag.query(question)
        return JSONResponse(content=result)
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content={"error": str(e)},
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"خطای غیرمنتظره در پاسخ‌دهی: {e}"},
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)



