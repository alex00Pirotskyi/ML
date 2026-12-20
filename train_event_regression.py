"""Temporal TAP regression entry point; uses the same serialized worker as the web UI."""
import argparse
from pathlib import Path
from event_workstation.engine import State,ROOT
from event_workstation.jobs import worker
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--state",type=Path,default=ROOT/"event_workstation"/"state")
    p.add_argument("--fp-cap",type=float,default=1.)
    a=p.parse_args()
    worker(State(a.state),"regression",{k:a.fp_cap for k in ("finger","fist","hand","other")})
if __name__=="__main__":main()
