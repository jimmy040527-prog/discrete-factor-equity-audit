from pathlib import Path
import sys
import copy
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models.gru_vq import GRUVQPredictor
from models.anchored_vq import AnchoredVQPredictor,log_assignments


def test_reference_kl_direction_and_identity():
    codes=torch.tensor([[0.,0.],[2.,0.]],dtype=torch.double)
    ref=log_assignments(torch.tensor([[.2,0.]],dtype=torch.double),codes,.5)
    online=log_assignments(torch.tensor([[1.7,0.]],dtype=torch.double),codes,.5)
    loss=(ref.exp()*(ref-online)).sum(-1).mean()
    expected=torch.distributions.kl_divergence(torch.distributions.Categorical(logits=ref),torch.distributions.Categorical(logits=online)).mean()
    torch.testing.assert_close(loss,expected)
    torch.manual_seed(42)
    model=AnchoredVQPredictor(GRUVQPredictor())
    r=model(torch.randn(7,20,8))
    assert r['anchor_kl'].item()<1e-7 and r['assignment_agreement'].item()==1


def test_optimizer_freezes_reference_and_codebook():
    torch.manual_seed(42)
    model=AnchoredVQPredictor(GRUVQPredictor())
    before=copy.deepcopy(model.state_dict())
    model.train();assert not model.reference.training and model.online.training
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
    r=model(torch.randn(7,20,8))
    loss=(r['prediction']-torch.randn(7,1)).square().mean()+.01*r['anchor_kl']
    loss.backward();optimizer.step()
    assert all(p.grad is None for p in model.reference.parameters())
    assert model.online.vq.codebook.weight.grad is None
    for name,value in before.items():
        if name.startswith('reference.') or name=='online.vq.codebook.weight':
            torch.testing.assert_close(value,model.state_dict()[name],rtol=0,atol=0)
    assert not torch.equal(before['online.encoder.gru.weight_ih_l0'],model.online.encoder.gru.weight_ih_l0)
    assert not torch.equal(before['online.head.weight'],model.online.head.weight)
