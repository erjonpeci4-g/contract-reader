"""The app: keeps contracts on this computer, reads them one after another, and serves the page."""
import json
import queue
import re
import threading
import time
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from reader.clauses import CLAUSES
from reader.contract import read_pages, sections, sentences
from reader.places import boxes, picture, shapes

HERE = Path(__file__).resolve().parent
STORE = HERE / "data/app"
MODEL = HERE / "models/contract-reader"
PORT = 8014
SURE, ALSO = 0.0, 2.0  # how sure the model must be of the best place, and of any others

app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
contracts, waiting, lock = {}, queue.Queue(), threading.RLock()
model = {"state": "loading"}


@app.middleware("http")
async def only_this_page(request: Request, call_next):
    """Other websites open in the same browser can't add or delete contracts."""
    origin = request.headers.get("origin")
    if origin and origin not in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
        return Response(status_code=403)
    return await call_next(request)


# Storage: one PDF and one JSON file for each contract

def save(c):
    with lock:
        if c["id"] in contracts:
            path = STORE / f"{c['id']}.json"
            path.with_suffix(".tmp").write_text(json.dumps(c), encoding="utf-8")
            path.with_suffix(".tmp").replace(path)


def add(name, data):
    c = dict(id=uuid.uuid4().hex[:12], name=name, added=time.time(), state="waiting", progress=0)
    (STORE / f"{c['id']}.pdf").write_bytes(data)
    with lock:
        contracts[c["id"]] = c
    save(c)
    waiting.put(c["id"])
    return c["id"]


def get(id):
    if id not in contracts:
        raise HTTPException(404)
    return contracts[id]


# Reading

def read(reader, c):
    path = STORE / f"{c['id']}.pdf"
    try:
        pages = read_pages(path)
    except Exception as e:
        return dict(state="failed", problem="It's locked with a password." if "assword" in str(e) else "It isn't a PDF I can open.")
    parts = sections(sentences(pages), reader.count)
    if sum(map(len, pages)) < 40 * len(pages):
        return dict(state="failed", problem="It's a scan, with no text in it to read.")
    started = time.perf_counter()

    def progress(done):
        c["progress"] = round(done, 3)

    found = reader.find(parts, CLAUSES, top=6, progress=progress)
    seconds = time.perf_counter() - started
    clauses = {}
    for clause in CLAUSES:
        places = sorted((f for f in found if f["clause"] == clause.id and f["sentences"]), key=lambda f: -f["score"])
        places = [f for i, f in enumerate(places) if f["score"] >= (ALSO if i else SURE)]
        clauses[clause.id] = [dict(
            page=f["sentences"][0]["page"], text=" ".join(s["text"] for s in f["sentences"]), mark=None,
            boxes=[dict(page=n, at=boxes(path, pages, [s for s in f["sentences"] if s["page"] == n]))
                   for n in sorted({s["page"] for s in f["sentences"]})]) for f in places]
    return dict(state="done", progress=1, seconds=round(seconds, 1), pages=shapes(path), clauses=clauses)


def work():
    from reader.ask import Model
    try:
        reader = Model(MODEL, max_batch=32, draft=8)
    except Exception as e:
        model.update(state="failed", problem=str(e))
        raise
    model["state"] = "ready"
    while True:
        c = contracts.get(waiting.get())
        if not c:
            continue  # deleted while it was waiting
        c["state"] = "reading"
        try:
            c.update(read(reader, c))
        except Exception as e:
            print("Failed:", c["id"], repr(e))
            reader.engine.clear()
            c.update(state="failed", problem="Something went wrong while reading it.")
        save(c)


# The page's requests

@app.get("/")
def page():
    return FileResponse(HERE / "app/page.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/state")
def state():
    with lock:
        return dict(model=model, clauses=[dict(id=c.id, name=c.name) for c in CLAUSES],
                    contracts=sorted(contracts.values(), key=lambda c: c["added"]))


@app.post("/api/contracts")
async def upload(request: Request, name: str):
    data = await request.body()
    name = re.sub(r"\.pdf$", "", Path(name).name, flags=re.I)[:120] or "Contract"
    return dict(id=add(name, data))


@app.post("/api/examples")
def examples():
    have = {c["name"] for c in contracts.values()}
    for path in sorted((HERE / "app/examples").glob("*.pdf")):
        if path.stem not in have:
            add(path.stem, path.read_bytes())
    return {}


@app.delete("/api/contracts/{id}")
def delete(id: str):
    get(id)
    with lock:
        del contracts[id]
        for end in ("pdf", "json"):
            (STORE / f"{id}.{end}").unlink(missing_ok=True)
    return {}


@app.put("/api/contracts/{id}/clauses/{clause}/{number}")
async def mark(id: str, clause: str, number: int, request: Request):
    c, value = get(id), (await request.json()).get("mark")
    if value not in (None, "right", "wrong"):
        raise HTTPException(422)
    try:
        c["clauses"][clause][number]["mark"] = value
    except (KeyError, IndexError):
        raise HTTPException(404)
    save(c)
    return {}


@app.get("/api/contracts/{id}/pages/{number}")
def page_picture(id: str, number: int):
    if not 1 <= number <= len(get(id).get("pages", [])):
        raise HTTPException(404)
    return Response(picture(STORE / f"{id}.pdf", number), media_type="image/png",
                    headers={"Cache-Control": "private, max-age=86400"})


if __name__ == "__main__":
    STORE.mkdir(parents=True, exist_ok=True)
    for path in STORE.glob("*.json"):
        c = json.loads(path.read_text(encoding="utf-8"))
        contracts[c["id"]] = c
    for c in sorted(contracts.values(), key=lambda c: c["added"]):
        if c["state"] in ("waiting", "reading"):  # it was closed before it finished
            c.update(state="waiting", progress=0)
            waiting.put(c["id"])
    threading.Thread(target=work, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
