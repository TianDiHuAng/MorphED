#!/usr/bin/env python3
"""Reproduce all manuscript model-summary columns from CSV or gzip CSV.

Requires pandas and numpy plus the bundled comparison_metrics.py.
--output names a CSV file. Input contains all planned request slots.
Endpoint columns hop/topology_hop are checked against the bundled definitions.
Rates and continuous descriptors use the original pocket-macro aggregation.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


from comparison_metrics import summarize, truth


def reproduce(candidates, output):
    if candidates.resolve() == output.resolve():
        raise ValueError('Input and output paths must differ')
    frame = pd.read_csv(candidates, compression='infer', low_memory=False)
    required = {
        'model', 'pocket', 'attempt', 'valid', 'connected', 'geometry3',
        'shape', 'phore_f1', 'qed', 'sa', 'morgan_similarity', 'molecule_id',
        'scaffold_changed', 'topology_changed', 'hop', 'topology_hop',
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    keys = ['model', 'pocket', 'attempt']
    if frame.empty or frame[keys].isna().any().any():
        raise ValueError('Request keys must be present in a nonempty table')
    if frame.duplicated(keys).any():
        raise ValueError('Duplicate model/pocket/attempt keys')
    attempts = pd.to_numeric(frame['attempt'], errors='raise')
    if not np.isfinite(attempts).all() or not attempts.eq(np.floor(attempts)).all():
        raise ValueError('Attempt indices must be finite integers')
    if not attempts.between(0, 99).all():
        raise ValueError('Expected request indices 0 through 99')
    if not frame.groupby(['model', 'pocket']).size().eq(100).all():
        raise ValueError('Each model/pocket must contain all 100 planned slots')
    connected = truth(frame['valid']) & truth(frame['connected'])
    geometry = connected & truth(frame['geometry3'])
    hop = (geometry & frame['shape'].ge(.8) & frame['phore_f1'].ge(.7)
           & truth(frame['scaffold_changed']))
    topology = hop & truth(frame['topology_changed'])
    if not truth(frame['hop']).equals(hop):
        raise ValueError('Stored hop differs from the manuscript endpoint definition')
    if not truth(frame['topology_hop']).equals(topology):
        raise ValueError('Stored topology_hop differs from the manuscript endpoint definition')
    summary, _ = summarize(frame)
    summary.to_csv(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        reproduce(args.candidates, args.output)
    except (OSError, ValueError) as error:
        parser.exit(2, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    main()
