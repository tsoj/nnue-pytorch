from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from ..quantize import QuantizationManager
from . import padded_grouped_linear as _padded

try:
    from .grouped_linear import grouped_l1, grouped_l1_applicable, grouped_l1_preferred
except (ImportError, OSError, RuntimeError):
    grouped_l1 = None

    def grouped_l1_applicable(x, weight, bias, count) -> bool:
        return False

    def grouped_l1_preferred(count) -> bool:
        return False


@torch.no_grad()
def split_subnets(layer: nn.Linear, subnets: int) -> list[nn.Linear]:
    """The separate layer of each subnet, from the layer of one stack (see StackedLinear.at_index)."""
    layers = []
    for weight, bias in zip(layer.weight.chunk(subnets), layer.bias.chunk(subnets)):
        part = nn.Linear(layer.in_features, len(bias))
        part.weight.copy_(weight)
        part.bias.copy_(bias)
        layers.append(part)
    return layers


def grouped_subnets(
    xs: Sequence[torch.Tensor],
    weight: torch.Tensor,
    bias: torch.Tensor,
    ls_indices: torch.Tensor,
    count: int,
) -> torch.Tensor:
    """grouped_l1 of every subnet on its own input: (batch, subnets * out), rows ordered by stack, then subnet.

    The kernels are made for about 32 outputs. With the 128 of four subnets in one call they are 4.5 times
    slower than with four calls (A6000, 1024 inputs). unbind and not slices: its backward is a single stack.
    """
    weights = weight.view(count, len(xs), -1, weight.shape[1]).unbind(1)
    biases = bias.view(count, len(xs), -1).unbind(1)
    return torch.cat(
        [
            grouped_l1(x, w.flatten(0, 1), b.flatten(), ls_indices, count)
            for x, w, b in zip(xs, weights, biases)
        ],
        dim=1,
    )


class StackedLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        count: int,
        quantization: QuantizationManager | None = None,
        layer_key: str | None = None,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.count = count
        self.linear = nn.Linear(in_features, out_features * count)

        self.quantization = quantization
        self.layer_key = layer_key

        self.group_factor_w = nn.ParameterList()
        self.group_factor_b = nn.ParameterList()
        self.group_maps: list[torch.Tensor] = []

        self._init_uniformly()

    def set_group_factors(self, maps: list[torch.Tensor]) -> None:
        """maps[f][stack] = group id of the stack under factor f (zero-initialised tables)."""
        for m in maps:
            g = int(m.max()) + 1
            self.group_factor_w.append(
                nn.Parameter(torch.zeros(g * self.out_features, self.in_features))
            )
            self.group_factor_b.append(nn.Parameter(torch.zeros(g * self.out_features)))
            self.register_buffer(
                f"group_map_{len(self.group_maps)}", m.clone().long(), persistent=False
            )
            self.group_maps.append(m.clone().long())

    @torch.no_grad()
    def keep_first_stacks(self, count: int) -> None:
        """Drop all but the first `count` stacks (before any group factors are set)."""
        rows = count * self.out_features
        self.linear.weight = nn.Parameter(self.linear.weight[:rows].clone())
        self.linear.bias = nn.Parameter(self.linear.bias[:rows].clone())
        self.linear.out_features = rows
        self.count = count

    @torch.no_grad()
    def coalesce_group_factors(self) -> None:
        ge = self.group_expansion()
        if ge is None:
            return
        self.linear.weight.add_(ge[0])
        self.linear.bias.add_(ge[1])
        for fw, fb in zip(self.group_factor_w, self.group_factor_b):
            fw.zero_()
            fb.zero_()

    def group_expansion(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """(count*out, in) weight and (count*out,) bias contributions of the group factors, or None."""
        if len(self.group_maps) == 0:
            return None
        w = 0
        b = 0
        for f, (fw, fb) in enumerate(zip(self.group_factor_w, self.group_factor_b)):
            m = getattr(self, f"group_map_{f}").to(fw.device)
            w = w + fw.view(-1, self.out_features, self.in_features)[m].reshape(
                self.count * self.out_features, self.in_features
            )
            b = b + fb.view(-1, self.out_features)[m].reshape(
                self.count * self.out_features
            )
        return w, b

    @torch.no_grad()
    def _init_uniformly(self) -> None:
        init_weight = self.linear.weight[0 : self.out_features, :]
        init_bias = self.linear.bias[0 : self.out_features]

        self.linear.weight.copy_(init_weight.repeat(self.count, 1))
        self.linear.bias.copy_(init_bias.repeat(self.count))

    def effective_weights(
        self, fake_quantize_weights: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Weight and bias of all stacks, with the group factors and (optionally) fake quantization applied."""
        weight = self.linear.weight
        bias = self.linear.bias
        ge = self.group_expansion()
        if ge is not None:
            weight = weight + ge[0]
            bias = bias + ge[1]
        if fake_quantize_weights:
            if self.quantization is None or self.layer_key is None:
                raise RuntimeError(
                    "self.quantization and self.layer_key are required to use fake quantize weights."
                )
            weight = self.quantization.fake_quantize_weights(
                weight, f"{self.layer_key}_weight"
            )
            bias = self.quantization.fake_quantize_weights(
                bias, f"{self.layer_key}_bias"
            )
        return weight, bias

    def forward(
        self,
        x: torch.Tensor,
        ls_indices: torch.Tensor,
        fake_quantize_weights: bool = False,
    ) -> torch.Tensor:
        weight, bias = self.effective_weights(fake_quantize_weights)

        if grouped_l1_preferred(self.count) and grouped_l1_applicable(
            x, weight, bias, self.count
        ):
            return grouped_l1(x, weight, bias, ls_indices, self.count)
        if grouped_l1_preferred(self.count) and _padded.applicable(x, weight, bias):
            return _padded.padded_grouped_linear(
                x, weight, bias, ls_indices, self.count
            )

        stacked_output = F.linear(x, weight, bias)

        return self.select_output(stacked_output, ls_indices)

    def select_output(
        self, stacked_output: torch.Tensor, ls_indices: torch.Tensor
    ) -> torch.Tensor:
        reshaped_output = stacked_output.reshape(-1, self.out_features)

        idx_offset = torch.arange(
            0,
            ls_indices.shape[0] * self.count,
            self.count,
            device=stacked_output.device,
        )
        indices = ls_indices.flatten() + idx_offset

        selected_output = reshaped_output[indices]

        return selected_output

    @torch.no_grad()
    def at_index(self, index: int) -> nn.Linear:
        layer = nn.Linear(self.in_features, self.out_features)

        begin = index * self.out_features
        end = (index + 1) * self.out_features

        layer.weight.copy_(self.linear.weight[begin:end, :])
        layer.bias.copy_(self.linear.bias[begin:end])
        ge = self.group_expansion()
        if ge is not None:
            layer.weight.add_(ge[0][begin:end, :])
            layer.bias.add_(ge[1][begin:end])

        return layer


class SubnetStackedLinear(StackedLinear):
    """The same layer of `subnets` parallel subnets: (batch, subnets, in) -> (batch, subnets, out).

    Subnets do not see each other's inputs. All their rows live in one (count * subnets * out, in) weight, ordered
    by stack, then subnet, then output, so that a stack is still one contiguous block of rows and everything
    defined on stacks (group factors, clipping, coalescing, at_index) applies as is. With one subnet the
    parameters are exactly those of StackedLinear.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        subnets: int,
        count: int,
        quantization: QuantizationManager,
        layer_key: str,
    ):
        super().__init__(
            in_features, subnets * out_features, count, quantization, layer_key
        )
        self.subnets = subnets
        self.subnet_out_features = out_features

    def forward(
        self,
        x: torch.Tensor,
        ls_indices: torch.Tensor,
        fake_quantize_weights: bool = False,
    ) -> torch.Tensor:
        n, out = self.subnets, self.subnet_out_features
        if n == 1:
            return (
                super()
                .forward(x.squeeze(1), ls_indices, fake_quantize_weights)
                .unsqueeze(1)
            )

        weight, bias = self.effective_weights(fake_quantize_weights)

        if x.is_cuda and grouped_l1_preferred(self.count):
            if n * out <= 32:
                # One bucketed matmul for all subnets, with a block-diagonal weight. For the
                # single output of a subnet this is about 4 times faster than separate calls.
                flat_x = x.flatten(1)
                diagonal = self.block_diagonal(weight)
                if grouped_l1_applicable(flat_x, diagonal, bias, self.count):
                    return grouped_l1(
                        flat_x, diagonal, bias, ls_indices, self.count
                    ).view(-1, n, out)
            elif grouped_l1_applicable(
                x[:, 0],
                weight[: self.count * out],
                bias[: self.count * out],
                self.count,
            ):
                return grouped_subnets(
                    x.unbind(1), weight, bias, ls_indices, self.count
                ).view(-1, n, out)

        weight = weight.view(self.count, n, out, self.in_features)
        bias = bias.view(self.count, n, out)
        rows = torch.arange(x.shape[0], device=x.device)
        stacks = ls_indices.flatten()
        outputs = []
        for i in range(n):
            stacked = F.linear(
                x[:, i], weight[:, i].flatten(0, 1), bias[:, i].flatten()
            )
            outputs.append(stacked.view(-1, self.count, out)[rows, stacks])
        return torch.stack(outputs, dim=1)

    def block_diagonal(self, weight: torch.Tensor) -> torch.Tensor:
        """`weight` as a (count * subnets * out, subnets * in) weight for the concatenated subnet inputs."""
        n, out = self.subnets, self.subnet_out_features
        blocks = weight.view(self.count, n, out, self.in_features)
        return (
            torch.diag_embed(blocks.permute(0, 2, 3, 1))
            .permute(0, 3, 1, 4, 2)
            .reshape(self.count * n * out, n * self.in_features)
        )


class FactorizedStackedLinear(StackedLinear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        count: int,
        quantization: QuantizationManager,
        layer_key: str,
        subnets: int = 1,
    ):
        """`subnets`: that many layers on the same input, their outputs next to each other in out_features."""
        super().__init__(in_features, out_features, count, quantization, layer_key)
        self.subnets = subnets

        self.factorized_linear = nn.Linear(in_features, out_features)
        self.zero_virtual_weights()

    def forward(
        self,
        x: torch.Tensor,
        ls_indices: torch.Tensor,
        fake_quantize_weights: bool = False,
    ) -> torch.Tensor:
        merged_weight = self.linear.weight + self.factorized_linear.weight.repeat(
            self.count, 1
        )
        merged_bias = self.linear.bias + self.factorized_linear.bias.repeat(self.count)
        ge = self.group_expansion()
        if ge is not None:
            merged_weight = merged_weight + ge[0]
            merged_bias = merged_bias + ge[1]

        if fake_quantize_weights:
            if self.quantization is None or self.layer_key is None:
                raise RuntimeError(
                    "self.quantization and self.layer_key are required to use fake quantize weights."
                )
            merged_weight = self.quantization.fake_quantize_weights(
                merged_weight, f"{self.layer_key}_weight"
            )
            merged_bias = self.quantization.fake_quantize_weights(
                merged_bias, f"{self.layer_key}_bias"
            )

        if grouped_l1_preferred(self.count) and grouped_l1_applicable(
            x, merged_weight, merged_bias, self.count
        ):
            if self.subnets > 1:
                return grouped_subnets(
                    [x] * self.subnets,
                    merged_weight,
                    merged_bias,
                    ls_indices,
                    self.count,
                )
            return grouped_l1(x, merged_weight, merged_bias, ls_indices, self.count)
        if grouped_l1_preferred(self.count) and _padded.applicable(
            x, merged_weight, merged_bias
        ):
            return _padded.padded_grouped_linear(
                x, merged_weight, merged_bias, ls_indices, self.count
            )

        stacked_output = F.linear(x, merged_weight, merged_bias)

        return self.select_output(stacked_output, ls_indices)

    @torch.no_grad()
    def zero_virtual_weights(self):
        self.factorized_linear.weight.zero_()
        self.factorized_linear.bias.zero_()

    @torch.no_grad()
    def at_index(self, index: int) -> nn.Linear:
        layer = super().at_index(index)

        layer.weight.add_(self.factorized_linear.weight)
        layer.bias.add_(self.factorized_linear.bias)

        return layer

    @torch.no_grad()
    def coalesce_weights(self) -> None:
        for i in range(self.count):
            begin = i * self.out_features
            end = (i + 1) * self.out_features

            self.linear.weight[begin:end, :].add_(self.factorized_linear.weight)
            self.linear.bias[begin:end].add_(self.factorized_linear.bias)
        ge = self.group_expansion()
        if ge is not None:
            self.linear.weight.add_(ge[0])
            self.linear.bias.add_(ge[1])
            for fw, fb in zip(self.group_factor_w, self.group_factor_b):
                fw.zero_()
                fb.zero_()

        self.zero_virtual_weights()
