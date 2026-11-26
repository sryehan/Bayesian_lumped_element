"""Run the whole pipeline in order: model checks, synthetic data, least squares, Bayesian fits."""
import subprocess, sys

for script in ["lem_model.py", "make_data.py", "fit_lsq.py", "fit_bayes.py", "fit_real.py"]:
    print(f"\n===== {script} =====", flush=True)
    subprocess.run([sys.executable, script], check=True)
