from pathlib import Path
import subprocess
import sys
import shutil

shutil.rmtree("analysis/plots/graphs")

script_dir = Path(__file__).resolve().parent
scripts = sorted(script_dir.glob("makePlot*.py"))

failed = []

for script in scripts:
    print(f"\nRunning {script.name}...", flush=True)

    result = subprocess.run([sys.executable, str(script)])

    if result.returncode != 0:
        failed.append(script.name)

print(f"\nFinished: {len(scripts) - len(failed)}/{len(scripts)} succeeded.")

if failed:
    print("Failed scripts:")
    for name in failed:
        print(f"  {name}")
    sys.exit(1)