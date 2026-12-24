"""Check archived metrics and the ten model summaries without model weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from reproduce_tables import reproduce

root = Path(__file__).resolve().parent
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "summary.csv"
    reproduce(root / "metrics.csv.gz", path)
    ref, result = [pd.read_csv(p).set_index("model").sort_index() for p in (root / "expected.csv", path)]
    if len(result) != 10 or not (result.pockets == 206).all() or not (result.attempts == 20600).all():
        raise ValueError("The model or pocket counts differ from the benchmark")
    pd.testing.assert_frame_equal(result, ref, check_dtype=False, rtol=0, atol=1e-12)
    print("PASS  10 protocols, 206 pockets each, 206,000 attempts. Summary matches expected.csv.")
    print(result[["scaffold_hop_hits", "topology_hop_hits"]].to_string())
