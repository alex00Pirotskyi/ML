"""Serialized background jobs. Work is performed on the user's own ML server."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time
import traceback

from .engine import State, ROOT, atomic_json, scan, teacher, apply_truth_policy, refresh_acceptance, expand_impacts

class Jobs:
    def __init__(self,st):
        self.st=st
        self.process=None
        self.lock=st.path/"job.lock"
        self.report=st.path/"job.json"
        self.log=st.path/"job.log"

    def busy(self):
        if self.process is not None and self.process.poll() is None:return True
        with self.lock.open("a") as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return True
            fcntl.flock(f,fcntl.LOCK_UN)
        return False

    def status(self):
        try:r=json.loads(self.report.read_text())
        except (FileNotFoundError,json.JSONDecodeError):r={"status":"idle"}
        active=self.busy()
        if not active and r.get("status")=="running":
            r=dict(r,status="interrupted",error="Worker exited or server restarted; see log.")
        if active:r=dict(r,status="running")
        r["can_stop"]=bool(active and r.get("action")=="regression" and
                           isinstance(r.get("pid"),int) and r.get("pid",0)>1 and
                           isinstance(r.get("started"),(int,float)))
        if self.log.exists():
            with self.log.open("rb") as f:
                f.seek(max(0,self.log.stat().st_size-14000))
                r["log"]=f.read().decode("utf-8",errors="replace")
        return r

    def stop_regression(self,pid,started):
        """Interrupt only the identified regression worker for this state.

        A pidfd pins the process identity even if it exits and its PID is
        reused. Validate the live command line and the saved job identity;
        never accept a caller-supplied PID as authority to signal a process.
        Works across web-server restarts on Linux with pidfd support.
        """
        job=self.status()
        if not job.get("can_stop"):
            raise RuntimeError("No interruptible regression training worker is running")
        if job.get("pid")!=pid or job.get("started")!=started:
            raise RuntimeError("Training job changed; refresh the page")
        if not hasattr(os,"pidfd_open") or not hasattr(signal,"pidfd_send_signal"):
            raise RuntimeError("Safe browser stop requires Linux pidfd support; use the terminal to interrupt the worker")
        fd=None
        try:
            fd=os.pidfd_open(pid,0)
            # Linux /proc/PID/cmdline separates arguments with NUL bytes.
            nul=bytes((0,))
            args=Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(nul).split(nul)
            args=[os.fsdecode(a) for a in args]
            # Match the actual launcher, not an arbitrary process containing
            # 'regression' in a command line or a different state directory.
            m=args.index("-m")
            if (args[m+1:m+3]!=["event_workstation.jobs","--state"] or
                    len(args)<=m+4 or Path(args[m+3]).resolve()!=self.st.path.resolve() or
                    args[m+4]!="regression"):
                raise RuntimeError("Worker identity could not be verified; no signal sent")
            current=self.status()
            if not current.get("can_stop") or (current.get("pid"),current.get("started"))!=(pid,started):
                raise RuntimeError("Training job changed; no signal sent")
            signal.pidfd_send_signal(fd,signal.SIGINT)
        except (FileNotFoundError,ProcessLookupError):
            raise RuntimeError("Training worker has already exited; refresh the page") from None
        except (ValueError,IndexError):
            raise RuntimeError("Worker identity could not be verified; no signal sent") from None
        finally:
            if fd is not None:os.close(fd)
        return {"stop_requested":True,"action":"regression"}

    def start(self,action,settings=None):
        if self.busy():raise RuntimeError("A scan or training job is already running")
        args=[sys.executable,"-u","-m","event_workstation.jobs","--state",str(self.st.path),action,
              "--settings",json.dumps(settings or {})]
        atomic_json(self.report,{"status":"running","action":action,"started":time.time()})
        try:
            with self.log.open("wb") as f:
                self.process=subprocess.Popen(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                                            start_new_session=True)
        except OSError as exc:
            atomic_json(self.report,{"status":"failed","action":action,"error":str(exc),"finished":time.time()})
            raise
        return {"started":action}

def worker(st,action,settings):
    with (st.path/"job.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            atomic_json(st.path/"job.json",{"status":"running","action":action,"started":time.time(),"pid":os.getpid()})
            # Automatic self-learning is independent of all previous review
            # policies. Do not migrate or mutate the old event database.
            if action not in ("selflearn","tap_score_v2","v10_check") and not (
                (action=="train" and (settings.get("selflearn") or settings.get("tap_score_v2"))) or
                (action=="regression" and (settings.get("tap_score_v2_session") or settings.get("v10_check") or settings.get("selflearn_regression")))
            ):
                apply_truth_policy(st)
            if action=="initialize":
                scan(st)
                expand_impacts(st)
                teacher(st)
            elif action=="teacher":
                if st.get("final_used"):raise RuntimeError("Final fold already opened")
                expand_impacts(st)
                teacher(st)
            elif action=="reference64":
                from .reference64 import refresh
                refresh(st)
            elif action=="selflearn":
                from .selflearn import run
                run(st,int(settings.get("rounds",3)))
            elif action=="tap_score_v2":
                from .tap_score_v2 import generate
                generate(st,settings.get("session_id"))
            elif action=="v10_check":
                from .v10_check import prepare
                prepare(st)
            elif action=="verify":
                if st.get("final_used"):raise RuntimeError("Final fold already opened")
                refresh_acceptance(st)
            elif action=="train":
                st.set("active_student",None)
                from .binary_f1 import train
                if not (settings.get("selflearn") or settings.get("tap_score_v2")):
                    expand_impacts(st)
                    if st.get("fit_revision",0)!=st.get("teacher_fit_revision",-1):
                        teacher(st)
                    elif st.get("review_revision",0)!=st.get("acceptance_revision",-1):
                        refresh_acceptance(st)
                train(st,settings)
            elif action=="regression":
                st.set("active_student",None)
                if not (settings.get("tap_score_v2_session") or settings.get("v10_check") or settings.get("selflearn_regression")):
                    expand_impacts(st)
                    if st.get("fit_revision",0)!=st.get("teacher_fit_revision",-1):
                        teacher(st)
                    elif st.get("review_revision",0)!=st.get("acceptance_revision",-1):
                        refresh_acceptance(st)
                from .student import train
                train(st,settings)
            elif action=="final":
                from .student import final_eval
                final_eval(st)
            else:raise ValueError("unknown job")
            atomic_json(st.path/"job.json",{"status":"complete","action":action,"finished":time.time()})
        except KeyboardInterrupt:
            atomic_json(st.path/"job.json",{"status":"stopped","action":action,
                         "finished":time.time(),"message":"Training interrupted by user" if action=="regression" else "Worker interrupted"})
            print("WORKER INTERRUPTED",action,flush=True)
        except BaseException as e:
            traceback.print_exc()
            atomic_json(st.path/"job.json",{"status":"failed","action":action,"error":str(e),"finished":time.time()})
            raise
        finally:fcntl.flock(lock,fcntl.LOCK_UN)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("action",choices=["initialize","teacher","verify","train","regression","final","reference64","selflearn","tap_score_v2","v10_check"])
    p.add_argument("--settings",default="{}")
    a=p.parse_args()
    worker(State(a.state),a.action,json.loads(a.settings))
if __name__=="__main__":main()
