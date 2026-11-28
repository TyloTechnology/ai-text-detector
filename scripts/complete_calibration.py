"""Verify and fit an isolated complete run, then optionally publish its caches and calibration."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
from verify_calibration_run import verify, calibrate, ROOT


def atomic_bytes(destination, data):
    temporary = None
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile("wb", dir=destination.parent, prefix=".calibration-publish-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def complete(run, publish=False):
    verification = verify(run)
    if not verification["ready_for_calibration"]:
        raise ValueError("The planned feature set is still incomplete")
    (run / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    with (run / "calibration-fit.txt").open("w") as log, contextlib.redirect_stdout(log):
        calibrate.main(["--features", str(run), "--output", str(run / "calibration.json")])
    calibration = run / "calibration.json"
    result = {"status": "fitted", "run": str(run), "verification": verification,
              "calibration_sha256": hashlib.sha256(calibration.read_bytes()).hexdigest(),
              "metrics_scope": "Calibration-fit metrics and separate held-out validation are different evidence."}
    if publish:
        manifest = json.loads((run / "manifest.json").read_text())
        for name in calibrate.COMPONENTS:
            canonical = ROOT / "data/features" / f"{name}.jsonl"
            if canonical.read_bytes() != (run / canonical.name).read_bytes():
                raise ValueError(f"Canonical document cache changed concurrently: {canonical.name}")
        destinations = [(run / f"{name}_windows.jsonl", ROOT / "data/features" / f"{name}_windows.jsonl")
                        for name in calibrate.COMPONENTS]
        # Do not silently overwrite a second writer's changed cache.
        for _, destination in destinations:
            expected = manifest["source_files"][destination.name]["sha256"]
            if hashlib.sha256(destination.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Canonical cache changed concurrently: {destination.name}; inspect before publishing")
        destinations.append((calibration, ROOT / "owenizer_detector/calibration.json"))
        backup = run / "previous"
        for source, destination in destinations:
            if destination.exists():
                old = backup / destination.relative_to(ROOT)
                old.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(destination, old)
            atomic_bytes(destination, source.read_bytes())
        result.update(status="published", calibration=str(ROOT / "owenizer_detector/calibration.json"))
    (run / "completion.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    print(json.dumps(complete(args.run.resolve(), args.publish), indent=2))
