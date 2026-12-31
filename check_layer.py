# Compare Kiln's layer 0 output with Hugging Face / PyTorch.
import numpy as np
import torch
from transformers import AutoModelForCausalLM

HIDDEN = 576

model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M", attn_implementation="eager"
).float().eval()

x = torch.from_numpy(np.fromfile("layer_in.bin", dtype="<f4").copy()).view(1, -1, HIDDEN)
kiln = torch.from_numpy(np.fromfile("layer_out.bin", dtype="<f4").copy()).view(1, -1, HIDDEN)

with torch.no_grad():
    result = model.model(inputs_embeds=x, output_hidden_states=True, use_cache=False)
expected = result.hidden_states[1]  # output of layer 0

max_diff = (kiln - expected).abs().max().item()
biggest = expected.abs().max().item()
print(f"biggest output: {biggest:.4f}")
print(f"biggest Kiln vs PyTorch difference: {max_diff:.8f}")
