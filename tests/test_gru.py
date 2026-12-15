from pathlib import Path
import sys
import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.gru import GRUEncoder, GRUPredictor


def test_shapes_and_gradients():
    torch.manual_seed(42)
    encoder = GRUEncoder(8, 32)
    assert encoder(torch.randn(7, 20, 8)).shape == (7, 32)
    assert encoder(torch.randn(1, 20, 8)).shape == (1, 32)
    model = GRUPredictor(8, 32)
    x, target = torch.randn(7, 20, 8), torch.randn(7, 1)
    before = model.head.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss = nn.MSELoss()(model(x), target)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert not torch.equal(before, model.head.weight)


def test_reload_matches_prediction(tmp_path):
    model = GRUPredictor().eval()
    x = torch.randn(3, 20, 8)
    path = tmp_path / 'weights.pt'
    torch.save(model.state_dict(), path)
    restored = GRUPredictor().eval()
    restored.load_state_dict(torch.load(path, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(model(x), restored(x))
