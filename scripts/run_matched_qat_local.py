"""Launch/resume the frozen CUDA study independently of the terminal session."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/matched_qat"
state_path = OUT / "run_state.json"
state = json.loads(state_path.read_text()) if state_path.exists() else {}
if state.get("pid"):
    process_info = Path(f"/proc/{state['pid']}/cmdline")
    if process_info.exists() and b"src/matched_qat.py" in process_info.read_bytes():
        raise RuntimeError(f"Study already running as PID {state['pid']}")
inputs = ROOT / "data/revision_qat_inputs"
assert (inputs / "training_data.npz").exists() and (inputs / "pilot_data.npz").exists()
command = [sys.executable, "-u", str(ROOT / "src/matched_qat.py"),
           "--data", str(inputs / "training_data.npz"), "--pilot-data", str(inputs / "pilot_data.npz"),
           "--protocol", str(OUT / "protocol.json"),
           "--development", str(ROOT / "results/ptq_confirmation/development.json"),
           "--selection", str(ROOT / "results/ptq_confirmation/selection.json"),
           "--output", str(OUT)]
with (OUT / "training.log").open("a") as log:
    log.write(f"\nRESUME {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    log.flush()
    process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
state.update(status="running", platform="local CUDA", pid=process.pid, persistent_inputs=str(inputs),
             log=str(OUT / "training.log"), cloud_sessions_active=False)
state_path.write_text(json.dumps(state, indent=2) + "\n")
print(json.dumps({"pid": process.pid, "output": str(OUT), "log": str(OUT / 'training.log')}))
