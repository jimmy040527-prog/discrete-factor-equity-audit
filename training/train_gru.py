"""Development training only: never reads evaluation targets into an evaluation loop."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.gru import GRUPredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/gru.json')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.epochs is not None:
        cfg['max_epochs'] = args.epochs
    if cfg['max_epochs'] < 1:
        raise ValueError('Need at least one epoch')
    out = (ROOT / args.output) if args.output else ROOT / cfg['output_dir']
    if (out / 'summary.json').exists():
        raise FileExistsError(f'Choose a new --output directory; existing run: {out}')
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.set_num_threads(2)
    data = ROOT / cfg['data_dir']
    arrays = np.load(data / 'windows.npz')
    meta = pd.read_csv(data / 'metadata.csv')
    if len(meta) != len(arrays['X']) or len(meta) != len(arrays['y']):
        raise ValueError('Arrays and metadata are not aligned')
    train = meta.split.eq('train').to_numpy()
    valid = meta.split.eq('valid').to_numpy()
    x_train = torch.from_numpy(arrays['X'][train].astype(np.float32))
    y_train = torch.from_numpy(arrays['y'][train].astype(np.float32)).reshape(-1, 1)
    x_valid = torch.from_numpy(arrays['X'][valid].astype(np.float32))
    y_valid = torch.from_numpy(arrays['y'][valid].astype(np.float32)).reshape(-1, 1)
    for a in [x_train, y_train, x_valid, y_valid]:
        if not len(a) or not torch.isfinite(a).all():
            raise ValueError('Empty or non-finite train/validation input')
    print('Data:', data, '| train:', len(x_train), '| validation:', len(x_valid), flush=True)
    print('History/features:', tuple(x_train.shape[1:]), '| Evaluation not scored', flush=True)
    model = GRUPredictor(x_train.shape[-1], cfg['hidden_dim'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=cfg['batch_size'], shuffle=True)
    valid_loader = DataLoader(TensorDataset(x_valid, y_valid), batch_size=512, shuffle=False)
    best_loss, best_epoch, stale = float('inf'), 0, 0
    best = None
    history = []
    for epoch in range(1, cfg['max_epochs'] + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            prediction = model(x)
            loss = loss_fn(prediction, y)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(x)
        model.eval()
        valid_total = 0.0
        with torch.no_grad():
            for x, y in valid_loader:
                valid_total += loss_fn(model(x), y).item() * len(x)
        mse = valid_total / len(x_valid)
        history.append({'epoch': epoch, 'train_mse': total / len(x_train), 'valid_mse': mse})
        print(f'Epoch {epoch:02d} | train MSE {total/len(x_train):.6f} | valid MSE {mse:.6f}', flush=True)
        if mse < best_loss:
            best_loss, best_epoch, stale = mse, epoch, 0
            best = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= cfg['patience']:
            break
    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(x) for x, _ in valid_loader]).numpy().ravel()
    result = meta.loc[valid, ['decision_date', 'entry_date', 'exit_date', 'permno']].copy()
    result['prediction'], result['label'] = pred, y_valid.numpy().ravel()
    rankic = []
    for _, group in result.groupby('decision_date'):
        if len(group) >= 3 and group.prediction.nunique() > 1 and group.label.nunique() > 1:
            rankic.append(group.prediction.rank().corr(group.label.rank()))
    summary = {'best_epoch': best_epoch, 'validation_mse': best_loss,
               'zero_prediction_mse': float(y_valid.square().mean()),
               'train_mean_prediction_mse': float((y_valid-y_train.mean()).square().mean()),
               'mean_daily_rankic': float(np.mean(rankic)) if rankic else None,
               'rankic_dates': len(rankic), 'train_samples': len(x_train),
               'validation_samples': len(x_valid), 'evaluation_scored': False,
               'parameter_count': sum(p.numel() for p in model.parameters()),
               'purpose': 'development; no portfolio or strategy performance claim'}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(cfg, indent=2))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    (out / 'data_snapshot.json').write_text((data / 'config_snapshot.json').read_text())
    (out / 'data_sha256.txt').write_text(hashlib.sha256((data / 'windows.npz').read_bytes()).hexdigest())
    pd.DataFrame(history).to_csv(out / 'history.csv', index=False)
    result.to_csv(out / 'validation_predictions.csv', index=False)
    torch.save({'state_dict': best, 'n_features': int(x_train.shape[-1]),
                'hidden_dim': cfg['hidden_dim'], 'features': arrays['features'].tolist(),
                'mean': arrays['mean'].tolist(), 'std': arrays['std'].tolist(),
                'best_epoch': best_epoch}, out / 'best_gru.pt')
    print(json.dumps(summary, indent=2))
    print('Saved to:', out)


if __name__ == '__main__':
    main()
