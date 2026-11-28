#!/usr/bin/env python3
"""Retro-tag all existing AE-SR runs with fm.type=AE_SR (one-off, 2026-11-28).

Scope (grill-me-with-docs decision, 2026-11-28): every ACTIVE run in the
`encdec.highres.*` and `transencdec.highres.*` experiments — gs, refit,
inversion (including the renamed `encdec.highres.inversion.evalerror`
campaign and the smoke sandboxes) — is an AE single-resolution
foundation-model run. The architecture (encdec/transencdec) is a separate
attribute (`fm.arch`); `fm.type` classifies the training paradigm.
Deleted runs are never touched (standing rule: ACTIVE_ONLY).

Idempotent: runs that already carry `fm.type` are skipped, so the script
can be re-run at any time to catch new untagged runs.

Usage:
    python3 retrotag_fm_type.py            # dry run: list what would be tagged
    python3 retrotag_fm_type.py --apply    # set the tags
"""
import json
import sys
import time
import urllib.parse
import urllib.request

URI = "http://gr14sm02.ep.petrobras.com.br:31947/api/2.0/mlflow"
PREFIXES = ("encdec.highres.", "transencdec.highres.")
TAG_KEY = "fm.type"
TAG_VALUE = "AE_SR"


def post(path, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(URI + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def search_experiments():
    exps, token = [], None
    while True:
        payload = {"max_results": 1000, "view_type": "ACTIVE_ONLY"}
        if token:
            payload["page_token"] = token
        r = post("/experiments/search", payload)
        exps += r.get("experiments", [])
        token = r.get("next_page_token")
        if not token:
            break
    return [e for e in exps if e["name"].startswith(PREFIXES)]


def search_runs(exp_id):
    runs, token = [], None
    while True:
        payload = {"experiment_ids": [exp_id], "run_view_type": 1,
                   "max_results": 1000}
        if token:
            payload["page_token"] = token
        r = post("/runs/search", payload)
        runs += r.get("runs", [])
        token = r.get("next_page_token")
        if not token:
            break
    return runs


def has_fm_type(run):
    tags = run.get("data", {}).get("tags", [])
    return any(t["key"] == TAG_KEY for t in tags)


def set_tag(run_id):
    post("/runs/set-tag", {"run_id": run_id, "key": TAG_KEY,
                           "value": TAG_VALUE})


def main():
    apply = "--apply" in sys.argv
    experiments = search_experiments()
    print("matched experiments:")
    for e in experiments:
        print("  %s (%s)" % (e["name"], e["experiment_id"]))

    total = already = tagged = failed = 0
    for e in experiments:
        runs = search_runs(e["experiment_id"])
        todo = [r for r in runs if not has_fm_type(r)]
        print("%-45s runs=%4d already-tagged=%4d to-tag=%4d"
              % (e["name"], len(runs), len(runs) - len(todo), len(todo)))
        for r in todo:
            total += 1
            if not apply:
                continue
            for attempt in (1, 2, 3):
                try:
                    set_tag(r["info"]["run_id"])
                    tagged += 1
                    break
                except Exception as exc:  # noqa: BLE001 — report and retry
                    if attempt == 3:
                        failed += 1
                        print("  FAILED %s: %s" % (r["info"]["run_id"], exc))
                    else:
                        time.sleep(2)
            if total % 50 == 0:
                print("  ... %d tagged so far" % tagged)
            time.sleep(0.05)

    print("\nsummary: to-tag=%d tagged=%d failed=%d (apply=%s)"
          % (total, tagged, failed, apply))
    if not apply:
        print("dry run — re-run with --apply to set the tags")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
