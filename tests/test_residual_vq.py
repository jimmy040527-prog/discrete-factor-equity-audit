import torch
from models.gru import GRUPredictor
from models.residual_vq import ResidualVQGRU


def make_model(use_residual=True):
    torch.manual_seed(17)
    base=GRUPredictor(8,6)
    model=ResidualVQGRU(base,torch.randn(4,6),torch.zeros(6),torch.ones(6),use_residual)
    return base,model


def test_zero_correction_exactly_preserves_pretrained_forecast():
    base,model=make_model();x=torch.randn(5,20,8)
    torch.testing.assert_close(model(x)['prediction'],base(x),rtol=0,atol=0)
    assert torch.equal(model(x)['correction'],torch.zeros(5,1))


def test_same_code_can_have_different_forecasts():
    base,model=make_model();model.centers.zero_();x=torch.randn(5,20,8)
    result=model(x)
    assert result['indices'].unique().numel()==1
    assert result['prediction'].unique().numel()>1


def test_correction_learns_and_reference_and_centers_stay_fixed():
    _,model=make_model();reference={k:v.clone() for k,v in model.reference.state_dict().items()};centers=model.centers.clone()
    model.train();assert not model.reference.training
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.001)
    result=model(torch.randn(5,20,8));result['prediction'].square().mean().backward()
    assert model.correction.weight.grad is not None and model.correction.weight.grad.norm()>0
    opt.step();assert model.correction.weight.norm()>0
    assert torch.equal(centers,model.centers)
    assert all(torch.equal(v,model.reference.state_dict()[k]) for k,v in reference.items())
    assert all(p.grad is None for p in model.reference.parameters())


def test_control_has_no_trainable_discrete_correction():
    _,model=make_model(False)
    assert not model.correction.weight.requires_grad
    x=torch.randn(5,20,8)
    torch.testing.assert_close(model(x)['prediction'],model.base(x),rtol=0,atol=0)


def test_checkpoint_reload_preserves_forecasts(tmp_path):
    from models.residual_vq import load_residual_checkpoint
    base,model=make_model();x=torch.randn(5,20,8);path=tmp_path/'model.pt'
    torch.save(dict(state_dict=model.state_dict(),pretrained=dict(n_features=8,hidden_dim=6,state_dict=base.state_dict()),use_residual=True),path)
    loaded,_=load_residual_checkpoint(path)
    torch.testing.assert_close(model(x)['prediction'],loaded(x)['prediction'],rtol=0,atol=0)
    assert all(not p.requires_grad for p in loaded.reference.parameters())


def test_penalized_decision_step_updates_only_discrete_correction():
    from training.train_trust_correction import train_episode
    torch.manual_seed(9);base=GRUPredictor(8,6);x=torch.randn(2,20,8)
    with torch.no_grad():centers=base.encoder(x)
    model=ResidualVQGRU(base,centers,torch.zeros(6),torch.ones(6),True)
    model.base.requires_grad_(False);before={k:v.clone() for k,v in model.state_dict().items()}
    item=dict(ids=[1,2],x=x,root=torch.eye(2,dtype=torch.double)*.1,y=torch.tensor([.02,-.01],dtype=torch.double),entry='2020-01-02')
    cfg=dict(max_weight=.8,risk_aversion=10.,buy_cost=.0005,sell_cost=.0005)
    opt=torch.optim.AdamW(model.correction.parameters(),lr=.0001,weight_decay=0)
    stats=train_episode(model,[item],None,cfg,opt,1000.)
    assert torch.isfinite(torch.tensor(stats['train_decision_loss']))
    assert not torch.equal(before['correction.weight'],model.correction.weight)
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items() if key!='correction.weight')
