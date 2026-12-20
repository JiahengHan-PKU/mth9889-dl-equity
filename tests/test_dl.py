"""Deep-learning framework: embargo, causal sequence inputs, determinism and cross-sectional equivariance."""
import numpy as np
import pytest
import torch

from eqdl.dl.data import MAX_N, DayData
from eqdl.dl.models import AlphaNet, NetConfig
from eqdl.dl.train import TrainConfig, fit_predict

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _toy(T=160, N=60, F=6, C=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(T, N, F, generator=g)
    beta = torch.randn(F, generator=g)
    y = (X @ beta) * 0.3 + torch.randn(T, N, generator=g)
    idx = torch.zeros(T, MAX_N, dtype=torch.long)
    idx[:, :N] = torch.arange(N)
    valid = torch.zeros(T, MAX_N, dtype=torch.bool)
    valid[:, :N] = True
    d = DayData(X=X.half().cuda(), S=torch.randn(T, N, C, generator=g).cuda(), idx=idx.cuda(), valid=valid.cuda(),
                y_z=y.cuda(), has_y=torch.ones(T, N, dtype=torch.bool).cuda(), vol_z=torch.zeros(T, N).cuda())
    d.set_columns(np.arange(F))
    return d


def test_embargo_is_enforced():
    d = _toy()
    with pytest.raises(AssertionError):
        fit_predict(d, NetConfig(n_features=6), TrainConfig(epochs=1), np.arange(0, 100), np.arange(103, 120))


def test_sequence_input_is_causal():
    d = _toy()
    days = torch.tensor([80, 90], device="cuda")
    seq0 = d.batch(days, seq_len=20)[1].clone()
    d.S[91:] = torch.randn_like(d.S[91:]) * 100
    d.S[81:90] = torch.randn_like(d.S[81:90]) * 100
    seq1 = d.batch(days, seq_len=20)[1]
    assert torch.equal(seq0[0], seq1[0])          # day 80 never sees days after 80
    assert not torch.equal(seq0[1], seq1[1])      # day 90 does see days 81 to 89


@pytest.mark.parametrize("enc", ["mlp", "gru"])
def test_training_is_deterministic_and_learns(enc):
    d = _toy()
    n = NetConfig(encoder=enc, n_features=6, seq_channels=3, seq_len=10, hidden=16)
    t = TrainConfig(epochs=15, lr=3e-3, batch_days=16)
    a = fit_predict(d, n, t, np.arange(20, 120), np.arange(127, 160), seed=3)
    b = fit_predict(d, n, t, np.arange(20, 120), np.arange(127, 160), seed=3)
    assert np.allclose(a["scores"], b["scores"], atol=1e-4)
    s = torch.as_tensor(a["scores"][:, :60]).flatten()
    y = d.y_z[127:160].cpu().flatten()
    assert torch.corrcoef(torch.stack([s, y]))[0, 1] > 0.2


def test_feature_encoder_is_permutation_equivariant():
    torch.manual_seed(0)
    net = AlphaNet(NetConfig(n_features=6, hidden=16)).cuda().eval()
    x = torch.randn(2, MAX_N, 6, device="cuda")
    m = torch.ones(2, MAX_N, dtype=torch.bool, device="cuda")
    perm = torch.randperm(MAX_N, device="cuda")
    with torch.no_grad():
        s = net(x, None, m)["score"]
        sp = net(x[:, perm], None, m[:, perm])["score"]
    assert torch.allclose(s[:, perm], sp, atol=1e-4)


def test_factor_vae_head_learns_without_future_labels_at_prediction():
    d = _toy()
    n = NetConfig(n_features=6, hidden=16, fvae=True)
    a = fit_predict(d, n, TrainConfig(epochs=15, lr=3e-3, batch_days=16), np.arange(20, 120), np.arange(127, 160))
    d.y_z[127:160] = torch.randn_like(d.y_z[127:160])         # prediction must not read the labels
    b = fit_predict(d, n, TrainConfig(epochs=15, lr=3e-3, batch_days=16), np.arange(20, 120), np.arange(127, 160))
    assert np.allclose(a["scores"], b["scores"], atol=1e-4)
    s = torch.as_tensor(a["scores"][:, :60]).flatten()
    y = _toy().y_z[127:160].cpu().flatten()
    assert torch.corrcoef(torch.stack([s, y]))[0, 1] > 0.2
