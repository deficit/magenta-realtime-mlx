import os
import sys

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

import mlx.core as mx
import mlx.nn as nn
from magenta_rt.depthformer.depthformer_mlx import load_model

import mlx.utils as utils

def main():
    input_path = "llm_base_mlx.safetensors"
    output_path = "llm_base_mlx_4bit.safetensors"

    if not os.path.exists(input_path):
        print(f"Error: Could not find {input_path}")
        sys.exit(1)

    print(f"Loading {input_path} (this will automatically transpose kernels to standard linear weights)...")
    model = load_model(input_path)

    print("Quantizing Linear layers to 4-bit (group_size=64)...")
    nn.quantize(model, group_size=64, bits=4)

    print("Downcasting remaining model weights to float16 and preparing to save...")
    flat_params = utils.tree_flatten(model.parameters())
    
    # Create the final flat dict with float16 conversion
    final_dict = {}
    for k, v in flat_params:
        if isinstance(v, mx.array) and v.dtype == mx.float32:
            final_dict[k] = v.astype(mx.float16)
        else:
            final_dict[k] = v

    print(f"Saving quantized weights to {output_path}...")
    mx.save_safetensors(output_path, final_dict)

    print("Done! The model is now 4-bit quantized and ready for high-speed inference.")

if __name__ == "__main__":
    main()
