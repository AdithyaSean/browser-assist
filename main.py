import asyncio
import traceback
import uuid
import os
from typing import Optional

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sse_starlette.sse import EventSourceResponse
from llm_ollama import OllamaChat

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# In-memory run state
run_queues: dict[str, asyncio.Queue[Optional[str]]] = {}

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/start")
async def start(task: str = Form(...)):
    run_id = str(uuid.uuid4())
    q: asyncio.Queue[Optional[str]] = asyncio.Queue()
    run_queues[run_id] = q
    asyncio.create_task(execute_task(run_id, task))
    return {"run_id": run_id}

@app.get("/events/{run_id}")
async def events(run_id: str):
    if run_id not in run_queues:
        async def not_found():
            yield {"event": "message", "data": "Run not found"}
            yield {"event": "end", "data": "done"}
        return EventSourceResponse(not_found())

    async def gen():
        q = run_queues[run_id]
        try:
            while True:
                msg = await q.get()
                if msg is None:
                    break
                yield {"event": "message", "data": msg}
        finally:
            # signal end and cleanup
            yield {"event": "end", "data": "done"}
            run_queues.pop(run_id, None)

    return EventSourceResponse(gen())

async def execute_task(run_id: str, task: str):
    q = run_queues[run_id]

    def send(msg: str):
        try:
            q.put_nowait(msg)
        except Exception:
            pass

    send("Initializing...")

    # Step and done callbacks to stream live progress
    async def _on_step(summary, agent_output, step_idx):
        try:
            txt = getattr(agent_output, "text", None) or getattr(agent_output, "final_result", None) or str(agent_output)
            url = getattr(summary, "url", None) or getattr(summary, "current_url", None)
            send(f"Step {step_idx}: {txt}" + (f" (url={url})" if url else ""))
        except Exception as e:
            send(f"Step {step_idx}: [callback error: {e}]")

    async def _on_done(history):
        try:
            send("Agent signaled done.")
        except Exception as e:
            send(f"Done callback error: {e}")

    # Try robust imports for browser-use
    Agent = None
    Browser = None
    BrowserConfig = None

    try:
        # Primary import path
        from browser_use import Agent as _Agent  # type: ignore
        Agent = _Agent
        send("Loaded browser-use Agent.")
    except Exception:
        try:
            from browser_use.agent import Agent as _Agent  # type: ignore
            Agent = _Agent
            send("Loaded browser-use Agent (fallback path).")
        except Exception as e:
            send(f"Failed to import Agent from browser-use: {e}")
            send("Ensure the virtualenv is active and browser-use is installed.")
            await finalize(q)
            return

    # Optional browser config (headful so user can see)
    try:
        try:
            from browser_use.browser.browser import Browser as _Browser, BrowserConfig as _BrowserConfig  # type: ignore
            Browser, BrowserConfig = _Browser, _BrowserConfig
        except Exception:
            from browser_use import Browser as _Browser, BrowserConfig as _BrowserConfig  # type: ignore
            Browser, BrowserConfig = _Browser, _BrowserConfig
    except Exception:
        # Browser optional; Agent may manage its own
        Browser, BrowserConfig = None, None

    # Create agent
    agent = None
    try:
        if Browser and BrowserConfig:
            try:
                browser = Browser(config=BrowserConfig(headless=False))  # type: ignore
                send("Browser configured (headful).")
                llm = OllamaChat(model=os.getenv("OLLAMA_MODEL", "gpt-oss:20b"), options={"num_predict": 256})
                send(f"LLM ready: {llm.name}")
                agent = Agent(task=task, llm=llm, browser=browser, use_vision=False, use_thinking=False, llm_timeout=120, step_timeout=240, include_tool_call_examples=True, validate_output=True, register_new_step_callback=_on_step, register_done_callback=_on_done)  # type: ignore
            except Exception as e:
                send(f"Headful Browser setup failed: {e}")
                send("Falling back to Agent default browser settings.")
                llm = OllamaChat(model=os.getenv("OLLAMA_MODEL", "gpt-oss:20b"), options={"num_predict": 256})
                send(f"LLM ready: {llm.name}")
                agent = Agent(task=task, llm=llm, use_vision=False, use_thinking=False, llm_timeout=120, step_timeout=240, include_tool_call_examples=True, validate_output=True, register_new_step_callback=_on_step, register_done_callback=_on_done)  # type: ignore
        else:
            llm = OllamaChat(model=os.getenv("OLLAMA_MODEL", "gpt-oss:20b"), options={"num_predict": 256})
            send(f"LLM ready: {llm.name}")
            agent = Agent(task=task, llm=llm, use_vision=False, use_thinking=False, llm_timeout=120, step_timeout=240, include_tool_call_examples=True, validate_output=True, register_new_step_callback=_on_step, register_done_callback=_on_done)  # type: ignore
    except Exception as e:
        send(f"Agent initialization error: {e}")
        await finalize(q)
        return

    # LLM info
    send("Using local Ollama as the LLM backend.")

    # Run the task
    try:
        send("Starting task in the browser...")
        result = await agent.run()  # type: ignore
        try:
            fr = getattr(result, "final_result", None)
            summary = fr() if callable(fr) else fr
            if not summary:
                summary = getattr(result, "text", None) or str(result)
        except Exception:
            summary = str(result)
        send("Task finished.")
        send(f"Result: {summary}")
    except Exception as e:
        send("Error during run.")
        send(str(e))
        send(traceback.format_exc())
    finally:
        await finalize(q)

async def finalize(q: asyncio.Queue[Optional[str]]):
    await asyncio.sleep(0.1)
    try:
        q.put_nowait(None)
    except Exception:
        pass
