"""Run every stage in order and save each stage's printout to outputs/<stage>_log.txt (~3 minutes)."""
import subprocess, sys, time
from pathlib import Path

SRC = Path(__file__).resolve().parent
STAGES = ["s1_explore", "s2_clean", "s3_frequency", "s4_severity", "s5_rating_table",
          "s6_gbm_compare", "s7_quote", "s8_australia"]
for s in STAGES:
    t = time.time()
    r = subprocess.run([sys.executable, f"{s}.py"], cwd=SRC, capture_output=True, text=True)
    (SRC.parent / "outputs" / f"{s.split('_')[0]}_log.txt").write_text(r.stdout + r.stderr)
    print(f"{s:<18} {'ok' if r.returncode == 0 else 'FAILED'}  ({time.time() - t:.0f}s)")
    if r.returncode:
        sys.exit(r.stderr[-2000:])
