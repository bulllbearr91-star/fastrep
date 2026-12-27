"""
tg_ai_answer_fast.py - channel post -> AI bot + LLM API (first wins) -> DM to TARGET
    pip install telethon aiohttp cryptg
    pip install uvloop          (optional, Linux/macOS only)
Control: type on / off / status in the terminal or in Saved Messages.
         type check in Saved Messages to test both AIs.
         type =real / =test in Saved Messages to switch CHANNEL and TARGET together.
         type ready in Saved Messages to warm up the connections.
Starts in TEST mode (CHANNEL_TEST -> TARGET_TEST).
"""
import asyncio
import base64
import io
import os
import re
import time
from types import SimpleNamespace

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
CHANNEL = peer(secret("ACHANNEL"))
TARGET = peer(secret("ATARGET"))
CHANNEL_TEST = peer(secret("ACHANNEL_TEST"))
TARGET_TEST = peer(secret("ATARGET_TEST"))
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
POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "0.5"))  # 0 = events only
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
BOT_LOADING_TIMEOUT = 180  # total wait if the bot showed a "loading" message
PROCESSING_WORDS = ("processing", "please wait", "one moment", "just a moment", "working on",
                    "in progress", "image recognition", "processes your request",
                    "\u23f3", "\U0001f914", "\u231b", "\u2328")
WEAK_WORDS = ("wait", "thinking", "typing", "generating", "loading")  # only with "..."
STATUS_LINE = re.compile(r"^\W*(analy[sz]ing|searching|loading|thinking|generating|processing|typing)"
                         r"(\s+(your|the)\s+\w+)?\W*$")
AD_WORDS = ("http", "t.me/", "www.", "sponsor", "promo", "advert")
# =====================================================

if not API_KEY:
    raise SystemExit("API key missing: set API_KEY or create api_key.txt")

client = TelegramClient(StringSession(SESSION_STRING), API_ID, API_HASH)
S = {"channel": None, "channel_id": None, "target": None, "http": None,
     "seen": set(), "last_id": 0, "bot_id": None, "pending": {}, "tasks": [], "running": set(),
     "modes": {}, "mode": None, "account": "", "loading": set()}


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
    if not t or re.fullmatch(r"[\W_]+", t) or STATUS_LINE.match(t):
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
    if is_processing(text):  # loading is not an answer; later edits are checked again
        S["loading"].add(key)
    else:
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
        done, _ = await asyncio.wait({fut}, timeout=BOT_TIMEOUT)
        if not done and sent.id in S["loading"]:
            print("[BOT] still loading - waiting longer")
            done, _ = await asyncio.wait({fut}, timeout=BOT_LOADING_TIMEOUT - BOT_TIMEOUT)
        if done:
            return fut.result()
        print("[BOT] timeout")
        return None
    finally:
        S["pending"].pop(sent.id, None)
        S["loading"].discard(sent.id)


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
                if tasks[t] == "api" and left:
                    print("[API] no answer -> waiting for the bot's answer")
        return None, None
    finally:
        for t in left:
            t.cancel()


async def keepalive():
    """Keeps the HTTPS connection open without spending model quota."""
    while True:
        await asyncio.sleep(KEEPALIVE)
        await ping_api()


async def ping_api():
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
    target = S["target"]  # fixed for this post, even if you switch while it is answered
    lag = time.time() - msg.date.timestamp()
    print(f"[LISTEN] post #{msg.id} via={via} | lag={lag:.1f}s | text={text[:60]!r}")
    if ARMED:
        await ask_and_answer(msg, target)


async def poller():
    while True:
        await asyncio.sleep(POLL_INTERVAL)
        channel = S["channel"]
        try:
            msgs = await client.get_messages(channel, limit=3, min_id=S["last_id"])
        except FloodWaitError as e:
            print(f"[POLL] flood wait {e.seconds}s - raise POLL_INTERVAL")
            await asyncio.sleep(e.seconds + 1)
            continue
        except Exception as e:
            print(f"[POLL] error: {e!r}")
            continue
        if channel is not S["channel"]:  # switched while reading: drop the old channel's posts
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


async def ask_and_answer(msg, target):
    t0 = time.perf_counter()
    answer, source = await first_answer(msg)
    t2 = time.perf_counter()
    if not answer:
        print(f"[FAIL] no answer for post #{msg.id}")
        return
    while True:
        try:
            await client.send_message(target, answer)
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


async def load_mode(channel, target):
    """Startup only: resolve everything once, so switching is instant."""
    if isinstance(channel, int) and channel > 0:
        channel = PeerChannel(channel)
    ch = await client.get_input_entity(channel)
    entity = await client.get_entity(ch)
    tg = await client.get_input_entity(target)
    tg_entity = await client.get_entity(tg)
    return {"channel": ch, "channel_id": utils.get_peer_id(entity), "target": tg,
            "channel_name": utils.get_display_name(entity),
            "target_name": utils.get_display_name(tg_entity),
            "target_id": utils.get_peer_id(tg_entity)}


def describe(name):
    m = S["modes"][name]
    return (f"Account: {S['account']}\n"
            f"Channel: {m['channel_name']} (id {m['channel_id']})\n"
            f"Target: {m['target_name']} (id {m['target_id']})")


async def activate(name):
    m = S["modes"][name]
    last = await client.get_messages(m["channel"], limit=1)
    # no await between these lines: channel and target change in one step
    S["mode"] = name
    S["channel"], S["channel_id"], S["target"] = m["channel"], m["channel_id"], m["target"]
    S["last_id"] = last[0].id if last else 0
    S["seen"].clear()  # two channels can use the same post numbers
    print(f"[SWITCH] {name.upper()} moves to:\n{describe(name)}")


async def check_ais(event):
    """Sends 'hii' to the API and the bot, replies with both answers."""
    await event.respond("Checking...")

    async def timed(name, coro):
        t0 = time.perf_counter()
        try:
            answer = await coro
        except Exception as e:
            answer = f"error: {e!r}"
        took = time.perf_counter() - t0
        await event.respond(f"{name} ({took:.1f}s): {answer or 'no answer'}")

    test_msg = SimpleNamespace(raw_text="hii", photo=None)
    await asyncio.gather(
        timed("API", ask_api("hii")),
        timed("BOT", ask_bot(test_msg)),
    )


@client.on(events.NewMessage(chats="me", outgoing=True))
async def on_saved(event):
    t = (event.raw_text or "").strip().lower()
    if t in ("check", "/check"):
        await check_ais(event)
        return
    if t == "ready":
        await ping_api()
        await event.respond(f"Ready. Mode = {S['mode'].upper()}, ARMED = {ARMED}")
        return
    if t in ("real", "test"):
        name = t
        if name == S["mode"]:
            await event.respond(f"Already on {name.upper()}")
            return
        try:
            await activate(name)
        except Exception as e:
            print(f"[SWITCH] failed: {e!r}")
            await event.respond(f"Switch failed, still on {S['mode'].upper()}: {e!r}")
            return
        warning = ("⚠️ WARNING: REAL mode. BOTH channel and target changed!" if name == "real"
                   else "Back to TEST mode. Both channel and target changed.")
        await event.respond(f"{warning}\n{describe(name)}\nARMED = {ARMED}")
        return
    if t in ("on", "/on"):
        set_armed(True)
    elif t in ("off", "/off"):
        set_armed(False)
    elif t not in ("status", "/status"):
        return
    await event.respond(f"ARMED = {ARMED} | mode = {S['mode'].upper()}")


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
            print(f"[MODE] ARMED = {ARMED} | {S['mode']}")


async def main():
    await client.connect()
    if not await client.is_user_authorized():
        raise SystemExit("SESSION_STRING is invalid or expired: create a new one")
    client.flood_sleep_threshold = 24 * 60 * 60  # startup: wait out any flood limit
    await client.get_dialogs()

    me = await client.get_me()
    S["account"] = f"{utils.get_display_name(me)} (id {me.id})"
    dc = client.session.dc_id
    where = {1: "Miami, USA", 2: "Amsterdam, Netherlands", 3: "Miami, USA",
             4: "Amsterdam, Netherlands", 5: "Singapore"}.get(dc, "unknown")
    print(f"[SERVER] account is on DC{dc} ({where})")
    S["bot_id"] = utils.get_peer_id(await client.get_entity(AI_BOT))
    S["modes"]["test"] = await load_mode(CHANNEL_TEST, TARGET_TEST)
    S["modes"]["real"] = await load_mode(CHANNEL, TARGET)

    S["http"] = aiohttp.ClientSession(
        headers={"Authorization": f"Bearer {API_KEY}"},
        timeout=aiohttp.ClientTimeout(total=ANSWER_TIMEOUT),
        connector=aiohttp.TCPConnector(keepalive_timeout=120, ttl_dns_cache=600),
    )
    test = await ask_api("Say OK")
    print(f"[API] warm-up: {test!r}")
    await activate("test")
    print(f"[START] dc={client.session.dc_id}")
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