# Compare Kiln's full model with Hugging Face / PyTorch.
import numpy as np
import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M", attn_implementation="eager"
).float().eval()

ids = [int(i) for i in open("token_ids.txt").read().split()]
kiln = torch.from_numpy(np.fromfile("logits.bin", dtype="<f4").copy())

with torch.no_grad():
    expected = model(torch.tensor([ids]), use_cache=False).logits[0, -1]

print(f"PyTorch next token: {expected.argmax().item()}")
print(f"Kiln next token:    {kiln.argmax().item()}")
print(f"biggest score: {expected.abs().max().item():.4f}")
print(f"biggest Kiln vs PyTorch difference: {(kiln - expected).abs().max().item():.6f}")
