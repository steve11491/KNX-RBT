"""Record the user's explicit chat decision without inventing individual listens."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from workflow import RUNTIME, STATE, LOCK, candidates, state, sha, atomic_json, export_reviewed


def main(message):
    if not message.strip():
        raise ValueError("An explicit user message is required")
    with LOCK:
        items = candidates()
        for item in items:
            if sha(Path(item["path"])) != item["sha256"]:
                raise RuntimeError(f"Source changed: {item['id']}")
        saved = state()
        timestamp = datetime.now(timezone.utc).isoformat()
        if STATE.exists():
            backup = RUNTIME / ("human-review-before-bulk-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json")
            backup.write_bytes(STATE.read_bytes())
        entries = []
        for item in items:
            entry = {"id":item["id"],"sha256":item["sha256"],"status":"approved",
                     "reviewer":"local_user","approval_method":"user_chat_bulk",
                     "source_message":message,"explicit_bulk_approval":True,
                     "explicit_listening_confirmation":False,"individual_listening_verified":False,
                     "note":"用户在聊天中要求全部通过，采用批量确认；未记录逐条试听操作。","updated_at":timestamp}
            saved["decisions"][item["id"]] = entry
            entries.append(entry)
        saved["schema_version"] = 2
        atomic_json(STATE,saved)
        with (RUNTIME/"review-audit.jsonl").open("a",encoding="utf-8") as handle:
            for entry in entries:
                handle.write(json.dumps(entry,ensure_ascii=False)+"\n")
    print(json.dumps(export_reviewed(),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--user-message",required=True)
    main(parser.parse_args().user_message)
