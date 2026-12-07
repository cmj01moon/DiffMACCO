"""Resumable phrase preprocessing. SQLite journal is separate from final cache.

Only explicit callers invoke the parser; synthetic tests inject a local mock.
No input manifest edits, automatic sample skipping, or incomplete final caches.
"""
import json
import os
from pathlib import Path
import sqlite3
import time
from urllib.error import URLError
from .cc3m import read_manifest
from ..utils.config import checked_path, file_fingerprint, fingerprint

EXTRACTION = "NP/VP/PP nested spans; exact-text dedup v1"


class IncompletePreprocessing(RuntimeError):
    pass


def precompute_phrases(manifest, output, parser, parser_metadata, *, resume=False,
                       checkpoint_every=100, max_attempts=3, retry_delay=1.0,
                       allow_server_paths=False, sleep=time.sleep, progress=None):
    if checkpoint_every < 1 or max_attempts < 1 or retry_delay < 0:
        raise ValueError("Invalid checkpoint/retry settings")
    if not all(parser_metadata.get(k) for k in ("version", "model")):
        raise ValueError("Record parser version and model")
    output = checked_path(output, allow_server_paths)
    if output.exists():
        raise FileExistsError("Completed output already exists; choose a new path")
    rows = read_manifest(manifest, allow_server_paths)
    metadata = {"schema": 1, "manifest_sha256": file_fingerprint(manifest, allow_server_paths),
                "parser": dict(parser_metadata, extraction=EXTRACTION), "sample_count": len(rows)}
    journal = output.with_name(output.name + ".progress.sqlite3")
    if journal.exists() != resume:
        raise ValueError("Existing journal requires --resume; resume requires an existing journal")
    output.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(journal)
    try:
        # Rollback journal (not WAL) is friendlier to shared storage; one writer.
        connection.execute("PRAGMA synchronous=FULL")
        if not resume:
            connection.execute("CREATE TABLE meta (value TEXT NOT NULL)")
            connection.execute("INSERT INTO meta VALUES (?)", (json.dumps(metadata, sort_keys=True),))
            connection.execute("CREATE TABLE samples (sample_index TEXT PRIMARY KEY, caption_sha256 TEXT NOT NULL, phrases TEXT, status TEXT NOT NULL, attempts INTEGER NOT NULL, error TEXT)")
            connection.commit()
        saved = json.loads(connection.execute("SELECT value FROM meta").fetchone()[0])
        if saved != metadata:
            raise ValueError("Preprocessing resume manifest/parser metadata mismatch")
        completed, pending = 0, 0
        try:
            for row in rows:
                key, caption_hash = str(row["sample_index"]), fingerprint(row["caption"])
                previous = connection.execute("SELECT caption_sha256,status,attempts FROM samples WHERE sample_index=?", (key,)).fetchone()
                if previous and previous[0] != caption_hash:
                    raise ValueError("Journal caption mismatch: " + key)
                if previous and previous[1] == "done":
                    completed += 1
                    continue
                attempts = previous[2] if previous else 0
                phrases, error = None, None
                for attempt in range(max_attempts):
                    attempts += 1
                    try:
                        phrases = parser(row["caption"])
                        if not isinstance(phrases, list) or not phrases:
                            raise ValueError("Zero phrases; sample must be reviewed, not replaced by full caption")
                        if any(not isinstance(p, dict) or not isinstance(p.get("text"), str)
                               or not p["text"].strip() or p.get("label") not in {"NP", "VP", "PP"} for p in phrases):
                            raise ValueError("Invalid phrase representation")
                        json.dumps(phrases, allow_nan=False)
                        error = None
                        break
                    except Exception as exc:
                        phrases = None
                        error = type(exc).__name__ + ": " + str(exc)
                        transient = isinstance(exc, (TimeoutError, ConnectionError, OSError, URLError))
                        if not transient or attempt + 1 == max_attempts:
                            break
                        sleep(min(retry_delay * (2 ** attempt), 30.0))
                status = "done" if phrases is not None else "failed"
                connection.execute("INSERT OR REPLACE INTO samples VALUES (?,?,?,?,?,?)",
                                   (key, caption_hash, json.dumps(phrases, ensure_ascii=False) if phrases is not None else None,
                                    status, attempts, error))
                completed += status == "done"
                pending += 1
                if pending >= checkpoint_every or status == "failed":
                    connection.commit()
                    pending = 0
                if progress:
                    progress({"sample_index": key, "status": status, "completed": completed,
                              "total": len(rows), "attempts": attempts, "error": error})
        finally:
            # Also flush on Ctrl-C/exception; abrupt process kill can replay at
            # most checkpoint_every-1 uncommitted successful samples.
            connection.commit()
        failures = connection.execute("SELECT sample_index,error FROM samples WHERE status!='done'").fetchall()
        if failures:
            raise IncompletePreprocessing(f"{len(failures)} failed samples; details in {journal}; fix cause and use --resume. First: {failures[0]}")
        if connection.execute("SELECT COUNT(*) FROM samples WHERE status='done'").fetchone()[0] != len(rows):
            raise IncompletePreprocessing("Journal sample count mismatch")
        if file_fingerprint(manifest, allow_server_paths) != metadata["manifest_sha256"]:
            raise ValueError("Manifest changed during preprocessing; final cache not published")
        # Stream export to avoid materializing all phrase entries + JSON string.
        temp = output.with_name(output.name + ".tmp")
        with temp.open("w", encoding="utf-8") as stream:
            header = dict(metadata, complete=True)
            stream.write(json.dumps(header, ensure_ascii=False)[:-1] + ', "samples": {')
            first = True
            for row in rows:
                key = str(row["sample_index"])
                caption_hash, serialized = connection.execute("SELECT caption_sha256,phrases FROM samples WHERE sample_index=? AND status='done'", (key,)).fetchone()
                if not first:
                    stream.write(",")
                stream.write(json.dumps(key) + ":" + json.dumps({"caption_sha256": caption_hash})[:-1]
                             + ', "phrases":' + serialized + "}")
                first = False
            stream.write("}}")
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(output)
        return {"completed": len(rows), "failed": 0, "output": str(output), "journal": str(journal)}
    finally:
        connection.close()
