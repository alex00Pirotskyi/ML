"""FastAPI: no data or tokens are bundled with the public frontend."""
import argparse
import hmac
import os
import sqlite3
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Depends, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from .store import Store

ROOT = Path(__file__).resolve().parents[2]


class Session(BaseModel):
    session: str = Field(min_length=1,max_length=100)


class Skip(Session):
    candidate_id: str = Field(min_length=64,max_length=64)


class Answer(Skip):
    request_id: str = Field(min_length=1,max_length=150)
    answer: Literal["tap","not_tap","unsure"]
    evidence_shown: bool = False


def create_app(store, token, origins):
    if len(token) < 24:
        raise ValueError("LABELING_TOKEN must have at least 24 characters")
    app = FastAPI(title="Tap Labeling",docs_url=None,redoc_url=None,openapi_url=None)
    app.add_middleware(CORSMiddleware,allow_origins=origins,allow_methods=["GET","POST"],
                       allow_headers=["Authorization","Content-Type"],allow_credentials=False)
    def authorize(authorization: str = Header(default="")):
        if not hmac.compare_digest(authorization.encode(),("Bearer "+token).encode()):
            raise HTTPException(401,"Invalid token")
    auth = [Depends(authorize)]

    @app.get("/health")
    def health():
        return {"ok":True}

    @app.get("/api/progress",dependencies=auth)
    def progress():
        return store.progress()

    @app.get("/api/next",dependencies=auth)
    def next_candidate(session: str = Query(min_length=1,max_length=100),exclude: str = ""):
        return {"candidate":store.next(session,exclude)}

    @app.post("/api/answers",dependencies=auth)
    def answer(body: Answer):
        try:
            seq = store.answer(body.candidate_id,body.session,body.request_id,body.answer,body.evidence_shown)
            return {"saved":True,"seq":seq}
        except (ValueError,sqlite3.IntegrityError) as exc:
            raise HTTPException(409,str(exc)) from exc

    @app.post("/api/answers/undo",dependencies=auth)
    def undo(body: Session):
        return {"candidate_id":store.undo(body.session)}

    @app.post("/api/skip",dependencies=auth)
    def skip(body: Skip):
        try:
            store.skip(body.session,body.candidate_id)
        except sqlite3.IntegrityError as exc:
            raise HTTPException(404,"Unknown candidate") from exc
        return {"saved":True}

    @app.post("/api/export",dependencies=auth)
    def export():
        return store.export()

    return app


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["scan","serve","run"])
    parser.add_argument("--data",type=Path,default=ROOT/"DATA"/"DATA_TAP")
    parser.add_argument("--labels",type=Path,default=None,help="optional validated contact sidecars")
    parser.add_argument("--state",type=Path,default=ROOT/"labeling_tool"/"state")
    parser.add_argument("--limit-per-folder",type=int,default=0,help="smoke only; use a separate state directory")
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8765)
    args=parser.parse_args()
    store=Store(args.state)
    if args.action in ("scan","run"):
        store.scan(args.data,args.labels,args.limit_per_folder)
    if args.action in ("serve","run"):
        origins=os.getenv("LABELING_ORIGINS","https://alex00pirotskyi.github.io").split(",")
        app=create_app(store,os.getenv("LABELING_TOKEN",""),[o.strip() for o in origins if o.strip()])
        uvicorn.run(app,host=args.host,port=args.port)


if __name__=="__main__":
    main()
