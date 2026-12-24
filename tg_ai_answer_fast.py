"""
tg_ai_answer_fast.py - channel post -> AI bot + LLM API (first wins) -> DM to TARGET
    pip install telethon aiohttp cryptg
    pip install uvloop          (optional, Linux/macOS only)
Control: type on / off / status in the terminal or in Saved Messages.
"""
import asyncio
import base64
import io
import os
import re
import time

import aiohttp
from telethon import TelegramClient, events, utils
from telethon.errors import FloodWaitError
from telethon.helpers import add_surrogate, del_surrogate
from telethon.sessions import StringSession
from telethon.tl.types import MessageEntityBlockquote, PeerChannel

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
AI_BOT = peer(secret("AI_BOT"))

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
BOT_TIMEOUT = 40  # seconds to wait for the bot's real answer
PROCESSING_WORDS = ("processing", "please wait", "one moment", "just a moment", "working on",
                    "in progress", "image recognition", "processes your request",
                    "\u23f3", "\U0001f914", "\u231b", "\u2328")
WEAK_WORDS = ("wait", "thinking", "typing", "generating", "loading")  # only with "..."
AD_WORDS = ("http", "t.me/", "www.", "sponsor", "promo", "advert")
# =====================================================

if not API_KEY:
    raise SystemExit("API key missing: set API_KEY or create api_key.txt")

client = TelegramClient(StringSession(SESSION_STRING), API_ID, API_HASH)
S = {"channel": None, "channel_id": None, "target": None, "http": None,
     "seen": set(), "last_id": 0, "bot_id": None, "pending": {}, "tasks": [], "running": set()}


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


def strip_reasoning(m):
    """Removes quote blocks, <think> parts and '>' lines from a bot message."""
    text = add_surrogate(m.message or "")  # entity offsets are UTF-16
    quotes = [e for e in (m.entities or []) if isinstance(e, MessageEntityBlockquote)]
    for e in sorted(quotes, key=lambda e: e.offset, reverse=True):
        text = text[:e.offset] + text[e.offset + e.length:]
    text = re.sub(r"<think>.*?(</think>|$)", "", del_surrogate(text), flags=re.S)
    return "\n".join(l for l in text.splitlines() if not l.lstrip().startswith(">")).strip()


def is_processing(text):
    t = text.strip().lower()
    if not t or re.fullmatch(r"[\W_]+", t):
        return True
    if len(t) < 200 and any(w in t for w in PROCESSING_WORDS):
        return True
    return len(t) < 80 and ("..." in t or "\u2026" in t) and any(w in t for w in WEAK_WORDS)


def is_ad(m):
    if m.media:
        return True
    if any(getattr(b, "url", None) for row in (m.buttons or []) for b in row):
        return True
    return any(w in (m.raw_text or "").lower() for w in AD_WORDS)


async def on_bot_message(event):
    if not event.is_private or event.chat_id != S["bot_id"] or event.out:
        return
    m = event.message
    if m.reply_to_msg_id:
        key = m.reply_to_msg_id
    else:  # no reply link: newest question sent before this message
        key = max((k for k in S["pending"] if k < m.id), default=None)
    fut = S["pending"].get(key)
    if not fut or fut.done() or is_ad(m):
        return
    text = strip_reasoning(m)
    if not is_processing(text):  # later edits are checked again
        fut.set_result(text[:500])


client.add_event_handler(on_bot_message, events.NewMessage())
client.add_event_handler(on_bot_message, events.MessageEdited())


async def ask_bot(msg):
    caption = f"{PROMPT}\n\nQUESTION:\n{msg.raw_text or ''}".strip()
    while True:
        try:
            if msg.photo:
                try:  # re-use the photo, no upload
                    sent = await client.send_file(S["bot_id"], msg.photo, caption=caption)
                except FloodWaitError:
                    raise
                except Exception:
                    buf = io.BytesIO(await msg.download_media(file=bytes))
                    buf.name = "question.jpg"
                    sent = await client.send_file(S["bot_id"], buf, caption=caption)
            else:
                sent = await client.send_message(S["bot_id"], caption)
            break
        except FloodWaitError as e:
            print(f"[BOT] flood wait {e.seconds}s - waiting")
            await asyncio.sleep(e.seconds + 1)
        except Exception as e:
            print(f"[BOT] send failed: {e!r}")
            return None
    fut = asyncio.get_running_loop().create_future()
    S["pending"][sent.id] = fut
    try:
        return await asyncio.wait_for(fut, BOT_TIMEOUT)
    except asyncio.TimeoutError:
        print("[BOT] timeout")
        return None
    finally:
        S["pending"].pop(sent.id, None)


async def ask_api_post(msg):
    photo = await download_photo(msg) if msg.photo else None
    if msg.photo and not photo and not msg.raw_text:
        return None
    return await ask_api(msg.raw_text or "", photo)


async def first_answer(msg):
    """Asks the bot and the API at the same time, returns (answer, source)."""
    tasks = {asyncio.create_task(ask_api_post(msg)): "api",
             asyncio.create_task(ask_bot(msg)): "bot"}
    left = set(tasks)
    try:
        while left:
            done, left = await asyncio.wait(left, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if not t.exception() and t.result():
                    return t.result(), tasks[t]
        return None, None
    finally:
        for t in left:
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
    answer, source = await first_answer(msg)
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
    print(f"[ANSWER] ({source}) {answer!r}")
    print(f"[TIME] {source}={t2 - t0:.2f}s | send={t3 - t2:.2f}s | mine={t3 - t0:.2f}s")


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
    S["bot_id"] = utils.get_peer_id(await client.get_entity(AI_BOT))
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
