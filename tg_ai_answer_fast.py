"""
tg_ai_answer_fast.py - channel post -> LLM API -> DM to TARGET
    pip install telethon aiohttp cryptg
    pip install uvloop          (optional, Linux/macOS only)
Control: type on / off / status in the terminal or in Saved Messages.
"""
import asyncio
import base64
import os
import re
import time

import aiohttp
from telethon import TelegramClient, events, utils
from telethon.errors import FloodWaitError
from telethon.sessions import StringSession
from telethon.tl.types import PeerChannel

# Faster event loop if available. Must be set before the client is created.
try:
    import uvloop
    asyncio.set_event_loop(uvloop.new_event_loop())
except ImportError:
    asyncio.set_event_loop(asyncio.new_event_loop())


def peer(v):
    v = (v or "").strip()
    return int(v) if re.fullmatch(r"-?\d+", v) else (v or None)


# ====================== SETTINGS ======================
def secret(name):
    value = (os.environ.get(name) or "").strip()
    if not value:
        raise SystemExit(f"Secret missing: {name}")
    return value


API_ID = int(secret("API_ID"))
API_HASH = secret("API_HASH")
SESSION_STRING = secret("SESSION_STRING")
CHANNEL = peer(secret("CHANNEL"))
TARGET = peer(secret("TARGET"))

API_URL = os.environ.get("API_URL", "https://api.groq.com/openai/v1/chat/completions")
MODELS_URL = API_URL.replace("/chat/completions", "/models")
API_KEY = (os.environ.get("API_KEY") or os.environ.get("AI_API")
           or os.environ.get("GROQ_API_KEY") or "").strip()
if not API_KEY and os.path.exists("api_key.txt"):
    with open("api_key.txt", encoding="utf-8") as f:
        API_KEY = f.read().strip()

MODEL = os.environ.get("MODEL") or "openai/gpt-oss-20b"
VISION_MODEL = os.environ.get("VISION_MODEL") or "qwen/qwen3.8-27b"
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "60"))
KEEPALIVE = float(os.environ.get("KEEPALIVE", "45"))
POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "1.0"))  # 0 = events only
PHOTO_THUMB = os.environ.get("PHOTO_THUMB", "-2")   # empty = full size
ANSWER_TIMEOUT = 4
RACE = int(os.environ.get("RACE", "2"))  # parallel copies of each question
ARMED = os.environ.get("ARMED", "false").lower() == "true"

PROMPT = (
    "Answer like a real person typing fast in a chat. Reply with ONLY the answer: "
    "a few words or one short sentence, casual, no markdown, no explanation, no reasoning. "
    "If it has options (A/B/C/D), give just the letter and short text. "
    "Same language as the question. If unsure, give your best short guess."
)
# =====================================================

if not API_KEY:
    raise SystemExit("API key missing: set API_KEY or create api_key.txt")

client = TelegramClient(StringSession(SESSION_STRING), API_ID, API_HASH)
S = {"channel": None, "channel_id": None, "target": None, "http": None,
     "seen": set(), "last_id": 0, "tasks": [], "running": set()}


def set_armed(value):
    global ARMED
    ARMED = value
    print(f"[MODE] ARMED = {ARMED}")


async def ask_once(question, photo_bytes=None):
    content, model = question, MODEL
    if photo_bytes:
        b64 = base64.b64encode(photo_bytes).decode()
        content = [
            {"type": "text", "text": question or "Answer the question in the image."},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]
        model = VISION_MODEL

    body = {"model": model,
            "messages": [{"role": "system", "content": PROMPT},
                         {"role": "user", "content": content}],
            "max_tokens": MAX_TOKENS, "temperature": 0}
    if "gpt-oss" in model.lower():
        body["reasoning_effort"] = "low"
        body["include_reasoning"] = False  # don't download unused reasoning text
        body["max_tokens"] = max(MAX_TOKENS, 300)
    elif "qwen" in model.lower():
        body["reasoning_effort"] = "none"

    for attempt in range(2):
        try:
            async with S["http"].post(API_URL, json=body) as r:
                data = await r.json(content_type=None)
                if r.status == 200:
                    text = data["choices"][0]["message"]["content"] or ""
                    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()[:500]
                print(f"[API] status {r.status}: {str(data)[:200]}")
                if r.status == 400 and "reasoning_effort" in body:
                    body.pop("reasoning_effort")
                    body.pop("include_reasoning", None)
                    body["max_tokens"] = max(MAX_TOKENS, 300)
                elif r.status in (429, 500, 502, 503):
                    await asyncio.sleep(0.3)
                else:
                    return None
        except asyncio.TimeoutError:
            print("[API] timeout")
            return None
        except Exception as e:
            print(f"[API] error: {e!r}")
    return None


async def ask_api(question, photo_bytes=None):
    """Send RACE copies at once, use the first answer, cancel the rest."""
    tasks = [asyncio.create_task(ask_once(question, photo_bytes))
             for _ in range(max(RACE, 1))]
    try:
        for done in asyncio.as_completed(tasks):
            answer = await done
            if answer:
                return answer
        return None
    finally:
        for t in tasks:
            t.cancel()


async def keepalive():
    """Keeps the HTTPS connection open without spending model quota."""
    while True:
        await asyncio.sleep(KEEPALIVE)
        try:
            async with S["http"].get(MODELS_URL) as r:
                await r.read()
        except Exception as e:
            print(f"[KEEPALIVE] {e!r}")


@client.on(events.NewMessage())
async def on_any_message(event):
    if event.chat_id == S["channel_id"]:
        await handle_post(event.message, "event")


async def handle_post(msg, via):
    text = msg.raw_text or ""
    if msg.id in S["seen"] or (not text and not msg.photo):
        return
    S["seen"].add(msg.id)
    S["last_id"] = max(S["last_id"], msg.id)
    lag = time.time() - msg.date.timestamp()
    print(f"[LISTEN] post #{msg.id} via={via} | lag={lag:.1f}s | text={text[:60]!r}")
    if ARMED:
        await ask_and_answer(msg)


async def poller():
    while True:
        await asyncio.sleep(POLL_INTERVAL)
        try:
            msgs = await client.get_messages(S["channel"], limit=3, min_id=S["last_id"])
        except FloodWaitError as e:
            print(f"[POLL] flood wait {e.seconds}s - raise POLL_INTERVAL")
            await asyncio.sleep(e.seconds + 1)
            continue
        except Exception as e:
            print(f"[POLL] error: {e!r}")
            continue
        for m in sorted(msgs, key=lambda x: x.id):
            if m.id not in S["seen"]:
                task = asyncio.create_task(handle_post(m, "poll"))
                S["running"].add(task)
                task.add_done_callback(S["running"].discard)


async def download_photo(msg):
    try:
        if PHOTO_THUMB:
            try:
                data = await msg.download_media(file=bytes, thumb=int(PHOTO_THUMB))
                if data:
                    return data
            except Exception:
                pass
        return await msg.download_media(file=bytes)
    except Exception as e:
        print(f"[PHOTO] failed: {e!r}")
        return None


async def ask_and_answer(msg):
    t0 = time.perf_counter()
    photo = await download_photo(msg) if msg.photo else None
    if msg.photo and not photo and not msg.raw_text:
        return
    t1 = time.perf_counter()
    answer = await ask_api(msg.raw_text or "", photo)
    t2 = time.perf_counter()
    if not answer:
        print(f"[FAIL] no answer for post #{msg.id}")
        return
    while True:
        try:
            await client.send_message(S["target"], answer)
            break
        except FloodWaitError as e:
            print(f"[SEND] flood wait {e.seconds}s - waiting")
            await asyncio.sleep(e.seconds + 1)
        except Exception as e:
            print(f"[SEND] failed: {e!r}")
            return
    t3 = time.perf_counter()
    print(f"[ANSWER] {answer!r}")
    print(f"[TIME] photo={t1 - t0:.2f}s | api={t2 - t1:.2f}s | "
          f"send={t3 - t2:.2f}s | mine={t3 - t0:.2f}s")


@client.on(events.NewMessage(chats="me", outgoing=True))
async def on_saved(event):
    t = (event.raw_text or "").strip().lower()
    if t in ("on", "/on"):
        set_armed(True)
    elif t in ("off", "/off"):
        set_armed(False)
    elif t not in ("status", "/status"):
        return
    await event.respond(f"ARMED = {ARMED}")


async def console():
    loop = asyncio.get_running_loop()
    while True:
        try:
            cmd = (await loop.run_in_executor(None, input)).strip().lower()
        except (EOFError, OSError):
            return
        if cmd in ("on", "off"):
            set_armed(cmd == "on")
        elif cmd == "status":
            print(f"[MODE] ARMED = {ARMED}")


async def main():
    await client.connect()
    if not await client.is_user_authorized():
        raise SystemExit("SESSION_STRING is invalid or expired: create a new one")
    client.flood_sleep_threshold = 24 * 60 * 60  # startup: wait out any flood limit
    await client.get_dialogs()

    ch = CHANNEL
    if isinstance(ch, int) and ch > 0:
        ch = PeerChannel(ch)
    S["channel"] = await client.get_input_entity(ch)
    entity = await client.get_entity(S["channel"])
    S["channel_id"] = utils.get_peer_id(entity)
    S["target"] = await client.get_input_entity(TARGET)
    target_name = utils.get_display_name(await client.get_entity(S["target"]))
    print(f"[START] channel={utils.get_display_name(entity)} "
          f"target={target_name} dc={client.session.dc_id}")

    S["http"] = aiohttp.ClientSession(
        headers={"Authorization": f"Bearer {API_KEY}"},
        timeout=aiohttp.ClientTimeout(total=ANSWER_TIMEOUT),
        connector=aiohttp.TCPConnector(keepalive_timeout=120, ttl_dns_cache=600),
    )
    test = await ask_api("Say OK")
    print(f"[API] warm-up: {test!r}")
    last = await client.get_messages(S["channel"], limit=1)
    if last:
        S["last_id"] = last[0].id
    set_armed(ARMED)

    # Show flood waits instead of letting Telethon sleep through them silently.
    client.flood_sleep_threshold = 0

    S["tasks"].append(asyncio.create_task(console()))
    if POLL_INTERVAL > 0:
        S["tasks"].append(asyncio.create_task(poller()))
    if KEEPALIVE > 0:
        S["tasks"].append(asyncio.create_task(keepalive()))
    try:
        await client.run_until_disconnected()
    finally:
        await S["http"].close()


client.loop.run_until_complete(main())
