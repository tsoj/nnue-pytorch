"""Parallel subnets on a shared feature transformer (--num-subnets)."""

import copy
import io
from types import SimpleNamespace

import pytest
import torch

from cross_check_eval import init_random_weights
from model.config import ModelConfig, NNUEConfig
from model.model import NNUEModel
from model.modules import stacked_linear
from model.modules.config import LayerStacksConfig
from model.modules.features import DEFAULT_FEATURES
from model.modules.layer_stacks import LayerStacks
from model.nnue import NNUE, calculate_sf_loss_from_pf
from model.quantize import QuantizationConfig, QuantizationManager
from model.utils.serialize import NNUEReader, NNUEWriter

COUNT = 192
L1, L2, L3, N = 128, 16, 32, 4


def _stacks(num_subnets, l2=L2):
    return LayerStacks(
        COUNT,
        LayerStacksConfig(L1=L1, L2=l2, L3=L3, num_subnets=num_subnets),
        QuantizationManager(QuantizationConfig()),
    )


def _randomize(stacks):
    with torch.no_grad():
        for p in stacks.parameters():
            p.uniform_(-0.2, 0.2)


@torch.no_grad()
def _extract(stacks, i):
    """Subnet i as a stand-alone net."""
    single = _stacks(1)
    for name in ("l1", "l2", "output"):
        src, dst = getattr(stacks, name), getattr(single, name)
        out = dst.out_features
        pairs = [(src.linear.weight, dst.linear.weight)]
        pairs += [(src.linear.bias, dst.linear.bias)]
        pairs += list(zip(src.group_factor_w, dst.group_factor_w))
        pairs += list(zip(src.group_factor_b, dst.group_factor_b))
        if name == "l1":
            pairs += [
                (src.factorized_linear.weight, dst.factorized_linear.weight),
                (src.factorized_linear.bias, dst.factorized_linear.bias),
            ]
        for s, d in pairs:
            d.copy_(s.view(-1, N, out, *s.shape[1:])[:, i].reshape(d.shape))
    return single


def _batch(size=64):
    x = torch.randint(0, 128, (size, L1)) / 128.0
    return x, torch.randint(0, COUNT, (size,))


def test_outputs_are_those_of_independent_nets():
    torch.manual_seed(0)
    stacks = _stacks(N)
    _randomize(stacks)
    x, idx = _batch()
    parts = [_extract(stacks, i)(x, idx, False, False) for i in range(N)]
    outputs = stacks(x, idx, False, False)
    torch.testing.assert_close(outputs, torch.cat(parts, dim=1), atol=1e-5, rtol=1e-5)


def test_subnets_start_different_and_all_train():
    torch.manual_seed(0)
    stacks = _stacks(N)
    for layer in (stacks.l1, stacks.l2, stacks.output):
        rows = layer.linear.weight.view(COUNT, N, -1)
        for i in range(N):
            for j in range(i):
                assert not torch.equal(rows[0, i], rows[0, j])
        # ... while the stacks of a subnet start equal
        assert torch.equal(rows[0], rows[1])

    x, idx = _batch()
    stacks(x, idx, True, True).square().sum().backward()
    for layer in (stacks.l1, stacks.l2, stacks.output):
        grads = layer.linear.weight.grad.view(COUNT, N, -1).abs().sum(dim=(0, 2))
        assert (grads > 0).all()


def test_block_diagonal_weight_matches_the_per_subnet_path():
    """The CUDA path of SubnetStackedLinear, with a dense matmul in place of the bucketed kernel."""
    torch.manual_seed(0)
    layer = _stacks(N).l2
    _randomize(layer)
    x, idx = torch.rand(64, N, 2 * L2), torch.randint(0, COUNT, (64,))
    weight, bias = layer.effective_weights(False)
    diagonal = layer.block_diagonal(weight)
    dense = torch.nn.functional.linear(x.flatten(1), diagonal, bias)
    selected = dense.view(64, COUNT, N, L3)[torch.arange(64), idx]
    torch.testing.assert_close(layer(x, idx), selected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_cpu(monkeypatch):
    """Outputs and gradients on the GPU, where the bucketed kernels are used if available."""
    calls = []
    kernel = stacked_linear.grouped_l1
    if kernel is not None:

        def counted(*args):
            calls.append(args)
            return kernel(*args)

        monkeypatch.setattr(stacked_linear, "grouped_l1", counted)

    torch.manual_seed(0)
    stacks = _stacks(N, l2=32)
    _randomize(stacks)
    on_gpu = copy.deepcopy(stacks).cuda()
    x, idx = _batch(4096)
    target = torch.randn(4096, N)

    outputs = stacks(x, idx, True, True)
    (outputs * target).sum().backward()
    gpu_outputs = on_gpu(x.cuda(), idx.cuda(), True, True)
    (gpu_outputs * target.cuda()).sum().backward()

    torch.testing.assert_close(gpu_outputs.cpu(), outputs, atol=1e-3, rtol=1e-3)
    for (name, p), q in zip(stacks.named_parameters(), on_gpu.parameters()):
        if p.grad is None:
            assert q.grad is None, name
            continue
        error = (q.grad.cpu() - p.grad).norm() / p.grad.norm().clamp_min(1e-6)
        assert error < 1e-3, (name, float(error))
    if kernel is not None and stacked_linear.grouped_l1_preferred(COUNT):
        # l1 and l2 for every subnet, the output for all: other ways only show as slow training
        assert len(calls) == 2 * N + 1


@pytest.mark.parametrize("num_subnets", [1, N])
def test_serialization_roundtrip(num_subnets):
    torch.manual_seed(1)
    config = ModelConfig(L1=L1, L2=L2, L3=L3, num_subnets=num_subnets)
    model = NNUEModel(DEFAULT_FEATURES, config)
    init_random_weights(model)
    data = bytes(NNUEWriter(model).buf)
    reader = NNUEReader(io.BytesIO(data), DEFAULT_FEATURES, config)
    assert reader.f.read() == b""
    assert bytes(NNUEWriter(reader.model, reader.description).buf) == data

    x, idx = _batch()
    expected = model.layer_stacks(x, idx, True, True)
    assert torch.equal(reader.model.layer_stacks(x, idx, True, True), expected)


def _loss_module(weight):
    config = NNUEConfig()
    config.loss_params.subnet_loss_weight = weight
    module = NNUE.__new__(NNUE)
    torch.nn.Module.__init__(module)
    module.config = config
    module.model = SimpleNamespace(
        quantization=QuantizationManager(QuantizationConfig())
    )
    module.lambda_scheduler = lambda **_: 1.0
    module._sf_loss_fn = calculate_sf_loss_from_pf
    module.max_steps = 1
    return module


def test_loss_combines_mean_and_single_subnets():
    torch.manual_seed(0)
    scorenet = torch.randn(256, N)
    score, outcome = 400 * torch.randn(256, 1), torch.randint(0, 3, (256, 1)) / 2
    batch = (None, None, None, None, outcome, score, None)

    def loss(outputs, weight=0.5):
        return _loss_module(weight).compute_loss_with_scorenet(outputs, batch, 0)

    of_mean = loss(scorenet.mean(dim=1, keepdim=True))
    of_singles = sum(loss(scorenet[:, i : i + 1]) for i in range(N)) / N
    torch.testing.assert_close(loss(scorenet, 0.0), of_mean)
    torch.testing.assert_close(loss(scorenet, 1.0), of_singles)
    torch.testing.assert_close(loss(scorenet, 0.3), 0.7 * of_mean + 0.3 * of_singles)


def test_row_weights_reach_both_parts_of_the_loss():
    torch.manual_seed(0)
    scorenet, score = torch.randn(256, N), 400 * torch.randn(256, 1)
    leela96 = torch.arange(256).view(-1, 1) % 2 == 0
    outcome = torch.randint(0, 3, (256, 1)) / 2

    def parts(rows, kind, weight):
        module = _loss_module(0.5)
        module.config.loss_params.leela96_loss_weight = weight
        rows = rows.flatten()
        batch = (None,) * 4 + ((outcome + 10 * kind)[rows], score[rows], None)
        return module.compute_loss_parts(scorenet[rows], batch, 0)

    everything = torch.ones_like(leela96)
    masked = parts(everything, 5 * leela96, 0.0)
    without = parts(~leela96, 0 * leela96, 1.0)
    for a, b in zip(masked, without):
        torch.testing.assert_close(a, b)
