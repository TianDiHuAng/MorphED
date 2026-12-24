"""Run one reproducibility check group from any working directory."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
GROUPS = {
    'summary': [['summary/check.py'], ['analysis/check_pockets.py']],
    'results': [['analysis/check_results.py'], ['analysis/audit_counts.py'], ['analysis/check_docking.py']],
    'benchmark': [['analysis/check_data.py','benchmark']],
    'features': [['analysis/feature_audit.py']],
    'pretraining': [['analysis/check_data.py','pretraining']],
    'training': [['analysis/check_data.py','finetuning'], ['analysis/check_data.py','pretraining']],
    'weights': [['00_code/check_models.py']],
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', nargs='?', default='summary', choices=GROUPS)
    group = parser.parse_args().group
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONOPTIMIZE'):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='',
               SWANLAB_MODE='disabled')
    with tempfile.TemporaryDirectory() as tmp:
        for script, *args in GROUPS[group]:
            cmd = [sys.executable, '-sB', str(ROOT / script), *args]
            if group != 'features':
                subprocess.run(cmd, cwd=tmp, env=env, check=True)
                continue
            # Collapse only the repeated header warning. Preserve all other diagnostics.
            result = subprocess.run(cmd, cwd=tmp, env=env, stderr=subprocess.PIPE, text=True)
            warnings = 0
            for line in result.stderr.splitlines():
                if line.endswith('Warning: molecule is tagged as 2D, but at least one Z coordinate is not zero. Marking the mol as 3D.'):
                    warnings += 1
                else:
                    print(line, file=sys.stderr)
            if warnings:
                print(f'RDKit reported {warnings} 2D headers with nonzero Z. Coordinates were read as 3D.', file=sys.stderr)
            result.check_returncode()

if __name__ == '__main__':
    main()
