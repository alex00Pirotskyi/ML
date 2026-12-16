"""Bootstrap the TAP regression inventory without running the V10 binary jobs."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from . import engine as E, selflearn as M

INVENTORY_KEY = "tap_inventory_v1"


def records(st, progress):
    if st.get("scan_complete"):
        # A workstation with an existing scan already has checked development
        # and validation rows. Never migrate its other workflows.
        return M._records(st)
    data = E.ROOT / "DATA"
    roadmap = data / "fold_roadmap_files.json"
    fingerprint = E.digest(roadmap.read_bytes())
    if st.get("roadmap") not in (None, fingerprint):
        raise RuntimeError("TAP roadmap changed. Use a new --state directory.")
    client = E.load_roadmap(roadmap, data)
    if client.plan != E.FILE_PLAN or client.n_folds != 5:
        raise RuntimeError("TAP requires the five gesture-aware file folds")
    # get_split checks recording IDs and both hashes using metadata alone.
    for fold in range(5):
        client.get_split(fold, "DATA_TAP")
    files = client.get_records("DATA_TAP")
    st.set("roadmap", fingerprint)
    with st.connect() as c:
        cached = {row["sha"]: dict(row) for row in c.execute("SELECT * FROM rec")}
    seen, rows = {}, []
    counts = Counter()
    contact = None
    for i, rec in enumerate(files, 1):
        if rec.category not in E.POS | E.NEG:
            raise RuntimeError("Unknown TAP category " + rec.category)
        rel = rec.path.relative_to(data).as_posix()
        info = client.get_file_info(rec.path, "DATA_TAP")
        sha = info.organized_content_sha256
        if not sha:
            raise RuntimeError("Missing recording hash for " + rel)
        identity = (rec.fold_id, rec.category)
        if sha in seen:
            if seen[sha] != identity:
                raise RuntimeError("Duplicate TAP data crosses fold or category")
            continue
        seen[sha] = identity
        row = cached.get(sha)
        if row and (row["path"], row["fold"], row["kind"]) != (rel, *identity):
            raise RuntimeError("TAP inventory changed. Use a new --state directory.")
        if row is None:
            if rec.fold_id in E.DEV:
                if contact is None:
                    contact = E.ContactModel()
                frame, _ = E.read_df(E.data_path(rel), sha)
                quality = E.contact_quality(frame, contact)
            else:
                # Verify the hash and electrodes only when validation/final
                # evaluation actually needs to open this recording.
                quality = "reserved" if rec.fold_id == E.FINAL else "deferred"
            row = dict(sha=sha, path=rel, fold=rec.fold_id, kind=rec.category,
                       subtype=E.subtype(rec.category, Path(rel).name),
                       quality=quality, duration=0., detail="TAP regression inventory")
            with st.connect() as c:
                c.execute("""INSERT INTO rec VALUES
                          (:sha,:path,:fold,:kind,:subtype,:quality,:duration,:detail)""", row)
        counts[row["quality"]] += 1
        if row["quality"] in ("checked", "deferred") and row["fold"] != E.FINAL:
            rows.append(M.effective_record(row))
        if i == 1 or i % 20 == 0 or i == len(files):
            E.atomic_json(progress, dict(stage="inventory", status="running",
                                        current=i, total=len(files), counts=dict(counts)))
    if set(cached) - set(seen):
        raise RuntimeError("Extra records in TAP inventory. Use a new --state directory.")
    st.set(INVENTORY_KEY, dict(counts))
    print("TAP INVENTORY", dict(counts), flush=True)
    return rows
