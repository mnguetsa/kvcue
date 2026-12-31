"""Run the browser recipe against a dedicated, idle smart service and real vLLM.

From a checkout with kvcue[server] and playwright installed, run
    python -m playwright install chromium
    python tools/live_chat.py

Use the default loopback ports, Qwen/Qwen3-0.6B, 16-token blocks, KV events,
prompt token details, typing and resume. Export KVCUE_APP_TOKEN and optionally
VLLM_API_KEY. This sends two real follow-ups and one warm-up. No cache reset.
"""

import asyncio
import json
import os
import runpy
import secrets
import socket
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from playwright.async_api import async_playwright
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, PlainTextResponse, Response
from starlette.routing import Route

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-0.6B"
ACTIVITY = "/api/chat/activity"
SEND = "/api/chat/send"
CHAT = runpy.run_path(str(ROOT / "examples/chat_vllm.py"))
RECIPE = (ROOT / "docs/recipes.md").read_text().split("```js\n", 1)[1].split("\n```", 1)[0]
FORM = """
<form id="chat"><input name="message" aria-label="Message"><button>Send</button></form>
<output></output>
<script>
const conversationId = "demo", csrfToken = "CSRF_TOKEN";
RECIPE
form.addEventListener("submit", async e => {
  e.preventDefault();
  const response = await fetch("/api/chat/send", {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-CSRF-Token": csrfToken},
    body: JSON.stringify({conversationId, message: form.elements.message.value})
  });
  document.querySelector("output").textContent = await response.text();
  form.reset();
});
</script>"""


class CheckFailed(Exception):
    pass


def check(condition, name):
    if not condition:
        raise CheckFailed(name)


@asynccontextmanager
async def serve(endpoint):
    routes = [Route("/", endpoint)] + [
        Route(p, endpoint, methods=["POST"]) for p in (ACTIVITY, SEND)
    ]
    config = uvicorn.Config(Starlette(routes=routes), log_level="critical", access_log=False)
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            await task


async def exercise(page, cue, worker, offline):
    session, csrf = secrets.token_urlsafe(), secrets.token_urlsafe()
    messages = CHAT["imported_chat"]()
    # A fresh nonce at the start of the first Qwen block makes this import cold.
    messages[0]["content"] = secrets.token_hex(16) + "\n" + messages[0]["content"]
    history = await CHAT["tokenize"](worker, MODEL, messages[:-1], generate=False)
    events, sends, handles = [], [], []
    hints = cue

    async def register(prompt):
        result = await cue.post("/v1/prefixes", json={"token_ids": prompt, "worker": "default"})
        prefix = result.raise_for_status().json()
        handles.append({"handle": prefix["handle"]})
        return prefix["cache_salt"]

    async def endpoint(request):
        nonlocal history
        if request.cookies.get("session") != session:
            return Response(status_code=401)
        if request.method == "GET":
            return HTMLResponse(FORM.replace("CSRF_TOKEN", csrf).replace("RECIPE", RECIPE))
        data = await request.json()
        if request.headers.get("x-csrf-token") != csrf or data.pop("conversationId", "") != "demo":
            return Response(status_code=403)
        if request.url.path == ACTIVITY:
            event = data.get("event")
            if set(data) != {"event"} or event not in ("resume", "typing", "cancel"):
                return Response(status_code=400)
            if event == "cancel":
                result = await hints.post("/v1/cancel", json=handles[-1])
                events.append((event, result.status_code))
                return Response(status_code=result.status_code)
            hint = {**handles[-1], "event": event}
            if event == "resume" and not events:
                hint["cached_tokens"] = 0
            try:
                result = await hints.post("/v1/hints", json=hint)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                events.append((event, "unreachable"))
                return Response(status_code=503)
            events.append((event, result.raise_for_status().json()["decision"]))
            return Response(status_code=204)

        # Only the normal inference route sees submitted text. No KVCue calls here.
        messages.append({"role": "user", "content": data["message"]})
        prompt = await CHAT["tokenize"](worker, MODEL, messages, generate=True)
        result = await worker.post(
            "/v1/completions",
            json=dict(
                model=MODEL,
                prompt=prompt,
                cache_salt=salt,
                add_special_tokens=False,
                max_tokens=32,
                temperature=0,
            ),
        )
        answer = result.raise_for_status().json()
        reply = answer["choices"][0]["text"]
        messages.append({"role": "assistant", "content": reply})
        usage = answer["usage"]
        hits = usage["prompt_tokens_details"]["cached_tokens"]
        shared = 0
        for old, new in zip(history, prompt, strict=False):
            if old != new:
                break
            shared += 1
        sends.append(
            dict(
                prompt_tokens=usage["prompt_tokens"],
                shared_tokens=shared // 16 * 16,
                cached_tokens=hits,
            )
        )
        history = prompt
        return PlainTextResponse(reply)

    async def metrics():
        return (await cue.get("/v1/metrics")).raise_for_status().json()

    async def type_draft(text, status=204):
        async with page.expect_response(base + ACTIVITY) as activity:
            await field.press_sequentially(text, delay=50)
        check((await activity.value).status == status, "typing")

    async def submit():
        async with page.expect_response(base + SEND) as sending:
            await page.get_by_role("button", name="Send").click()
        check((await sending.value).ok, "inference")
        await page.wait_for_function("document.querySelector('input').value === ''")
        check((await page.locator("output").inner_text()).strip(), "visible_reply")
        usage = sends[-1]
        check(usage["prompt_tokens"] == len(history), "prompt_length")
        check(4096 <= usage["shared_tokens"] <= usage["cached_tokens"] <= len(history), "reuse")

    try:
        salt = await register(history)
        before = await metrics()
        async with serve(endpoint) as base:
            cookie = dict(url=base, name="session", value=session, httpOnly=True, sameSite="Strict")
            api = page.context.request
            probe = {"event": "typing", "conversationId": "demo"}
            url = base + ACTIVITY
            check((await api.post(url, data=probe)).status == 401, "no_session")
            await page.context.add_cookies([cookie])
            check((await api.post(url, data=probe)).status == 403, "no_csrf")
            other = await api.post(
                url, data={**probe, "conversationId": "other"}, headers={"X-CSRF-Token": csrf}
            )
            check(other.status == 403, "wrong_chat")
            requests = []
            page.on("request", lambda r: requests.append(r))
            async with page.expect_response(base + ACTIVITY) as resume:
                await page.goto(base)
            check((await resume.value).status == 204, "resume")
            field = page.get_by_role("textbox")
            await type_draft("Which bridge was inspected?")
            after = await metrics()
            check(after.get("completed", 0) == before.get("completed", 0) + 1, "warm_before_send")
            await submit()

            check(await register(history) == salt, "tenant_salt")
            await type_draft("Discard this private draft")
            placement = await cue.post("/v1/placement", json=handles[-1])
            expected = len(history) // 16 * 16
            check(
                placement.status_code == 200
                and placement.json() == {"worker": "default", "cached_tokens": expected},
                "event_placement",
            )
            async with page.expect_response(base + ACTIVITY) as cancel:
                await field.fill("")
            check((await cancel.value).status == 204, "cancel")
            check(
                (await cue.post("/v1/placement", json=handles[-1])).status_code == 204,
                "cancel_clears_placement",
            )

            # Point only this gateway's activity route at a bound, non-listening port.
            hints = offline
            await type_draft("At what time?", status=503)
            await submit()

            check(
                events
                == [
                    ("resume", "queued"),
                    ("typing", "duplicate"),
                    ("typing", "queued"),
                    ("cancel", 204),
                    ("typing", "unreachable"),
                ],
                "event_sequence",
            )
            check(len(requests) == 8 and requests[0].url == base + "/", "request_count")
            sent = [r.post_data_json for r in requests if r.url == base + SEND]
            check(
                sent
                == [
                    {"conversationId": "demo", "message": question}
                    for question in ("Which bridge was inspected?", "At what time?")
                ],
                "submitted_messages",
            )
            activity = [r.post_data_json for r in requests if r.url == base + ACTIVITY]
            check(
                activity == [{"conversationId": "demo", "event": e} for e, _ in events],
                "draft_privacy",
            )
            return dict(
                ok=True,
                events=events,
                warm_before_send=True,
                event_cached_tokens=expected,
                draft_private=True,
                sends=sends,
            )
    finally:
        for handle in handles:
            (await cue.post("/v1/forget", json=handle)).raise_for_status()


async def main():
    key = os.getenv("VLLM_API_KEY")
    auth = {"Authorization": f"Bearer {os.environ['KVCUE_APP_TOKEN']}"}
    with socket.socket() as dead:
        dead.bind(("127.0.0.1", 0))
        async with (
            httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{int(os.getenv('LIVE_SERVICE_PORT', '8787'))}",
                headers=auth,
                trust_env=False,
            ) as cue,
            httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{int(os.getenv('LIVE_WORKER_PORT', '8000'))}",
                timeout=60,
                trust_env=False,
                headers={"Authorization": f"Bearer {key}"} if key else {},
            ) as worker,
            httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{dead.getsockname()[1]}", timeout=0.25, trust_env=False
            ) as offline,
            async_playwright() as playwright,
            await playwright.chromium.launch() as browser,
        ):
            page = await browser.new_page()
            page.set_default_timeout(65000)
            return await exercise(page, cue, worker, offline)


if __name__ == "__main__":
    try:
        print(json.dumps(asyncio.run(main())))
    except Exception as error:
        # Never echo HTTP responses, browser traces, user content or credentials.
        reason = str(error) if type(error) is CheckFailed else type(error).__name__
        print(json.dumps(dict(ok=False, error=reason)))
        raise SystemExit(1) from None
