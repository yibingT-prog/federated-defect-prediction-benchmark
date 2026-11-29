"""Run provenance, delivery manifests and independent member03 checks.

This complements (and does not replace) the shared course verifier owned by member05.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

REPO = Path(__file__).resolve().parents[2]
FROZEN = REPO / 'experiments/homogeneous/feddp-resource-20261116'
sys.path.insert(0, str(FROZEN))
from common import read, save, load_data, predict
from metrics import chosen_threshold, classification, effort
from storage import save


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_manifest(target):
    task = read(FROZEN / 'tasks.json')[target]
    paths = [FROZEN / n for n in ('protocol.json', 'tasks.json', 'data_manifest.json', 'target_splits.json')]
    paths.append(FROZEN / 'splits' / f'{target}_splits.json')
    paths.extend(FROZEN / 'data' / f'{n}.csv' for n in [target, *task['sources'], task['public']])
    return {p.relative_to(REPO).as_posix(): sha256(p) for p in paths}


def code_state():
    paths = ['experiments/course', 'experiments/homogeneous/feddp-resource-20261116']
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--', *paths], cwd=REPO, text=True)
    return dict(code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
                training_code_dirty=bool(dirty.strip()))


def extra_metrics(y, probability, threshold):
    tn, fp, fn, tp = confusion_matrix(y, probability >= threshold, labels=[0, 1]).ravel()
    return dict(Precision=float(tp / (tp + fp)) if tp + fp else 0.0,
                Accuracy=float((tp + tn) / (tp + tn + fp + fn)),
                confusion_matrix=dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)),
                precision_zero_division=0)


def manifest(folder):
    folder = Path(folder)
    save(folder / 'artifact_manifest.json', dict(files=[
        dict(path=p.name, bytes=p.stat().st_size, sha256=sha256(p))
        for p in sorted(folder.iterdir()) if p.is_file() and p.name != 'artifact_manifest.json'],
        model=dict(path='final_model.pt', sha256=sha256(folder/'final_model.pt'))
        if (folder/'final_model.pt').exists() else None))


def verify(folder):
    import torch
    # Import late: train imports the provenance helpers above.
    from train import LR
    folder = Path(folder)
    m, cfg = read(folder/'metrics.json'), read(folder/'config.json')
    _, task, clients, target, public, audit = load_data(m['target'])
    history = read(folder/'history.json')
    assert [h['round'] for h in history] == list(range(1, cfg['rounds'] + 1))
    recorded_config = m['identity']['config']
    # Earlier run identities recorded target/seed outside the training config.
    # Delivery may add those two CLI metadata fields, never change parameters.
    assert set(cfg) - set(recorded_config) <= {'target', 'seed'}
    assert {k: cfg[k] for k in recorded_config} == recorded_config
    assert cfg.get('target', m['target']) == m['target']
    assert cfg.get('seed', m['seed']) == m['seed']
    assert cfg['method'] == m['method']
    assert m['identity']['inputs'] == input_manifest(m['target'])
    assert set(clients).isdisjoint({m['target'], task['public']})
    assert task['public'] == 'camel-1.6' and len(clients) == 10
    assert read(folder/'data_audit.json') == audit
    progress = read(folder/'progress.json')
    assert progress['round'] == cfg['rounds'] and progress['status'] == 'completed'
    assert progress['identity'] == m['identity']
    pred = pd.read_csv(folder/'predictions.csv')
    val = pd.read_csv(folder/'validation_predictions.csv')
    assert np.array_equal(pred.row, target['query']) and np.array_equal(pred.y, target['y'])
    assert np.array_equal(pred['loc'], target['loc'])
    assert set(val.project) == set(clients)
    assert not val.duplicated(['project', 'row']).any()
    assert len(val) == sum(len(c['vy']) for c in clients.values())
    for frame in (pred, val):
        assert np.isfinite(frame.probability).all() and frame.probability.between(0, 1).all()
    pairs = []
    model = LR(target['x'].shape[1])
    model.load_state_dict(torch.load(folder/'final_model.pt', map_location='cpu', weights_only=True))
    assert np.allclose(predict(model, target['x']), pred.probability, atol=1e-6, rtol=1e-5)
    for name, c in clients.items():
        v = val[val.project == name]
        assert np.array_equal(v.row, c['validation']) and np.array_equal(v.y, c['vy'])
        assert np.allclose(predict(model, c['vx']), v.probability, atol=1e-6, rtol=1e-5)
        pairs.append((v.y.to_numpy(), v.probability.to_numpy()))
    threshold = chosen_threshold(pairs)
    assert threshold == m['threshold']
    y, p = pred.y.to_numpy(), pred.probability.to_numpy()
    loc = pred['loc'].to_numpy() if m['effort_valid'] else np.full(len(y), np.nan)
    expected = {**classification(y, p, threshold), **effort(y, p, loc), **extra_metrics(y, p, threshold)}
    differences = {}
    for k, v in expected.items():
        if isinstance(v, dict) or v is None:
            assert m['metrics'][k] == v, k
        else:
            differences[k] = abs(m['metrics'][k] - v)
            assert np.isclose(m['metrics'][k], v, atol=1e-7, rtol=1e-6), k
    for key in ('MCC', 'Recall'):
        expected_macro = float(np.mean([classification(y, p, threshold)[key] for y, p in pairs]))
        assert np.isclose(m['source_validation_macro_'+key], expected_macro, atol=1e-7, rtol=1e-6)
    counts = {name: int(2*max(np.bincount(c['y'], minlength=2))) for name, c in clients.items()}
    for h in history:
        assert h['aggregation_sample_counts'] == counts
        assert np.isfinite(h['local_loss'])
        if m['method'] == 'fedavg_lr':
            assert h['kd_loss'] is None and h['public_indices'] == [] and h['alpha_min'] is None
        else:
            ids = h['public_indices']
            assert len(set(ids)) == len(ids) == min(cfg['public_sample_limit'], len(public))
            assert min(ids) >= 0 and max(ids) < len(public) and np.isfinite(h['kd_loss'])
            if m['method'] == 'feddp_uniform_teacher':
                assert np.isclose(h['alpha_min'], 1/len(clients)) and np.isclose(h['alpha_max'], 1/len(clients))
    provenance = read(folder/'provenance.json')
    assert provenance['inputs'] == m['identity']['inputs']
    report = dict(ok=True, verifier='member03-artifacts-v1', verifier_sha256=sha256(__file__),
                  rounds=len(history), source_rows=len(val), test_rows=len(pred),
                  metrics_max_abs_difference=max(differences.values(), default=0),
                  model_replay_atol=1e-6, model_replay_rtol=1e-5,
                  training_code_committed=not provenance['training_code_dirty'],
                  team_acceptance='pending', checks=['row identities', 'labels', 'probabilities',
                  'source validation threshold', 'client macro metrics', 'test metrics',
                  'model replay', 'aggregation counts', 'method records', 'input hashes'])
    save(folder/'verification.json', report)
    manifest(folder)
    return report
