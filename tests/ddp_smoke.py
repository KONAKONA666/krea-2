"""Two-GPU NCCL smoke test for fused rank-64 INT8 LoRA DDP."""

import os

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from krea2.quantization.int8 import INT8Linear, LinearLoraINT8


class TinyLora(nn.Module):
    def __init__(self, device):
        super().__init__()
        source = nn.Linear(256, 256, bias=True, device=device)
        quantized = INT8Linear.from_linear(
            source, device=device, quantization_type="rowwise"
        )
        self.proj = LinearLoraINT8.from_int8_linear(
            quantized, rank=64, alpha=64
        )

    def forward(self, value):
        return self.proj(value)


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    torch.manual_seed(123)
    model = TinyLora(device)
    wrapped = DistributedDataParallel(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    generator = torch.Generator(device=device).manual_seed(1000 + local_rank)
    value = torch.randn(
        32, 256, generator=generator, device=device, dtype=torch.bfloat16
    )
    loss = wrapped(value).float().square().mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    gathered = [
        torch.empty_like(model.proj.lora_B) for _ in range(dist.get_world_size())
    ]
    dist.all_gather(gathered, model.proj.lora_B)
    for tensor in gathered[1:]:
        torch.testing.assert_close(gathered[0], tensor, atol=0, rtol=0)
    if local_rank == 0:
        print("DDP rank-64 INT8 LoRA smoke passed", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
