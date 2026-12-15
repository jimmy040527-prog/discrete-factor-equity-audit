from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.vq import VectorQuantizer
from models.gru import GRUEncoder


def test_nearest_codes_and_straight_through():
    vq = VectorQuantizer(num_codes=3, embedding_dim=2)
    with torch.no_grad():
        vq.codebook.weight.copy_(torch.tensor([[0., 0.], [2., 0.], [0., 2.]]))
    z = torch.tensor([[1.8, 0.1], [0.1, 1.9]], requires_grad=True)
    result = vq(z)
    assert result['indices'].tolist() == [1, 2]
    torch.testing.assert_close(result['quantized'], vq.codebook(result['indices']))
    result['quantized'].sum().backward()
    torch.testing.assert_close(z.grad, torch.ones_like(z))
    assert vq.codebook.weight.grad is None


def test_loss_gradient_routes():
    vq = VectorQuantizer(4, 3)
    z = torch.randn(5, 3, requires_grad=True)
    result = vq(z)
    result['codebook_loss'].backward()
    assert z.grad is None
    assert vq.codebook.weight.grad.abs().sum() > 0
    vq.zero_grad(set_to_none=True)
    vq(z)['commitment_loss'].backward()
    assert z.grad.abs().sum() > 0
    assert vq.codebook.weight.grad is None


def test_gru_vq_joint_update():
    torch.manual_seed(42)
    encoder, vq = GRUEncoder(), VectorQuantizer()
    head = torch.nn.Linear(32, 1)
    params = list(encoder.parameters()) + list(vq.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.001)
    before = [p.detach().clone() for p in (encoder.gru.weight_ih_l0, vq.codebook.weight, head.weight)]
    result = vq(encoder(torch.randn(7, 20, 8)))
    prediction = head(result['quantized'])
    loss = torch.nn.functional.mse_loss(prediction, torch.randn(7, 1)) + result['vq_loss']
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    optimizer.step()
    for old, new in zip(before, (encoder.gru.weight_ih_l0, vq.codebook.weight, head.weight)):
        assert not torch.equal(old, new)


def test_integrated_model_reload(tmp_path):
    from models.gru_vq import GRUVQPredictor
    model = GRUVQPredictor().eval()
    x = torch.randn(4, 20, 8)
    result = model(x)
    assert result['prediction'].shape == (4, 1)
    path = tmp_path / 'vq.pt'
    torch.save(model.state_dict(), path)
    restored = GRUVQPredictor().eval()
    restored.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(result['prediction'], restored(x)['prediction'])
