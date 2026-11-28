"""Check an isolated feature run against its frozen inputs and the legacy document cache."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("calibrate", ROOT / "scripts/calibrate.py")
calibrate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibrate)


def verify(run, partial=False):
    manifest = json.loads((run / "manifest.json").read_text())
    for relative in ("data/eval.jsonl", "data/mixed.jsonl", "data/window_ids.txt",
                     "owenizer_detector/models.py", "owenizer_detector/text.py"):
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        if actual != manifest["source_files"][relative]["sha256"]:
            raise ValueError(f"An extraction input changed during the run: {relative}")
    texts = {row["id"]: row for path in (ROOT / "data/eval.jsonl", ROOT / "data/mixed.jsonl")
             for row in calibrate.jl(path)}
    planned = set((ROOT / "data/window_ids.txt").read_text().split())
    components = {}
    for name in calibrate.COMPONENTS:
        path = run / f"{name}_windows.jsonl"
        content = path.read_text()
        # An active writer may be partway through its final record. Never accept that record.
        if partial and content and not content.endswith("\n"):
            content = content[:content.rfind("\n") + 1]
        rows = [json.loads(line) for line in content.splitlines() if line.strip()]
        windows = {row["id"]: row for row in rows}
        if len(windows) != len(rows):
            raise ValueError(f"Duplicate window IDs for {name}")
        calibrate.validate_windows({name: windows}, texts, set(windows) if partial else planned)
        documents = calibrate.feature_rows(run / f"{name}.jsonl")
        expected_documents = {row["id"] for row in calibrate.jl(ROOT / "data/eval.jsonl")}
        if not expected_documents <= documents.keys():
            raise ValueError(f"Incomplete original document cache for {name}")
        deltas = [abs(row["doc"] - documents[id_]["doc"]) for id_, row in windows.items() if id_ in documents]
        max_delta = max(deltas, default=0)
        if max_delta > 0.001:
            raise ValueError(f"{name}: fresh document logits differ from the original cache (max {max_delta})")
        missing = planned - windows.keys()
        components[name] = {"window_documents": len(windows), "planned_missing": len(missing),
                            "fresh_document_checks": len(deltas), "max_document_logit_delta": max_delta}
    return {"ready_for_calibration": all(c["planned_missing"] == 0 for c in components.values()),
            "planned_window_documents": len(planned), "components": components,
            "source_hashes_unchanged": True, "span_alignment_verified": True,
            "scope": "Feature/provenance validation, not a detector accuracy or rewrite-success claim."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    report = verify(args.run.resolve(), args.partial)
    (args.run / ("verification-partial.json" if args.partial else "verification.json")).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if args.partial or report["ready_for_calibration"] else 2)
