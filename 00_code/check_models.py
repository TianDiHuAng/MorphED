"""Check the archived model and EMA state dictionaries on CPU."""
from pathlib import Path
import json
import hashlib
import sys
import subprocess

code = Path(__file__).resolve().parent
root = code.parent
if len(sys.argv) == 1:
    for snapshot in ('pretraining', 'pocket_finetuning'):
        subprocess.run([sys.executable, '-B', __file__, snapshot], check=True)
    sys.exit(0)

import torch
torch.set_num_threads(2)
snapshot = sys.argv[1]
folder = code / 'snapshots' / snapshot
sys.path[:0] = [str(folder / 'scripts'), str(folder / 'src')]
from train import _build_model

registry = json.loads((root / '02_weights/checkpoints.json').read_text())
for name, record in registry.items():
    if (name in {'pocket_stage_a', 'protein_pocket_filtered'}) != (snapshot == 'pocket_finetuning'):
        continue
    f = root / record['checkpoint_relative']
    if hashlib.sha256(f.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError(f'Unexpected digest for {name}')
    state = torch.load(f, map_location='cpu', weights_only=True)
    config = json.loads((root / record['embedded_config']).read_text())
    if config != state['config'] or state['epoch'] != record['epoch']:
        raise ValueError(f'Configuration or epoch mismatch for {name}')
    model = _build_model(config)
    for key in ('model', 'model_ema'):
        # The clean and representation checkpoints omit the optional count projection.
        # Match the original sampler's narrow compatibility rule.
        if name == 'ligand_only_clean' or name.startswith('representation_'):
            expected = {f'count_ed_feature_proj.{i}.{param}'
                        for i in (0, 2) for param in ('weight', 'bias')}
            missing, unexpected = model.load_state_dict(state[key], strict=False)
            if set(missing) != expected or unexpected or model.enable_count_ed_features:
                raise ValueError((name, key, missing, unexpected, model.enable_count_ed_features))
            print(f'{name} {key} verified four absent parameters in disabled count projection')
        else:
            model.load_state_dict(state[key], strict=True)
    print(f'PASS {name} epoch {state["epoch"]} on CPU', flush=True)
    del model, state
