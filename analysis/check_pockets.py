"""Compare all 2,060 protocol/pocket rows with the archived pocket table."""
from pathlib import Path
import sys
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'summary'))
from comparison_metrics import summarize

keys = ['model', 'pocket']
frame = pd.read_csv(root / 'summary/metrics.csv.gz', low_memory=False)
_, observed = summarize(frame)
reference = pd.read_csv(root / 'paper/per_pocket.csv').set_index(keys, verify_integrity=True)
pd.testing.assert_frame_equal(observed.sort_index(), reference.sort_index(),
                              check_dtype=False, atol=1e-12, rtol=0)
test = pd.read_csv(root / 'paper/benchmark.csv')
cases = set(test.key.str.replace('/', '_', regex=False))
if len(cases) != 206 or any(set(rows.pocket) != cases for _, rows in frame.groupby('model')):
    raise ValueError('Pocket identifiers differ from the case list')
print('PASS  2060 model/pocket rows, 18 values per row and 206 distinct benchmark cases.')
