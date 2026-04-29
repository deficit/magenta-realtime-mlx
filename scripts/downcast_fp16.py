import os
import sys

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

import mlx.core as mx
from magenta_rt.depthformer.depthformer_mlx import load_model
import mlx.utils as utils

def main():
    input_path = "llm_base_mlx.safetensors"
    output_path = "llm_base_mlx_fp16.safetensors"

    if not os.path.exists(input_path):
        print(f"Error: Could not find {input_path}")
        sys.exit(1)

    print(f"Loading {input_path} (transposing kernels to weights)...")
    model = load_model(input_path)

    print("Downcasting model weights to float16...")
    flat_params = utils.tree_flatten(model.parameters())
    
    final_dict = {}
    for k, v in flat_params:
        if isinstance(v, mx.array) and v.dtype == mx.float32:
            final_dict[k] = v.astype(mx.float16)
        else:
            final_dict[k] = v

    print(f"Saving float16 weights to {output_path}...")
    mx.save_safetensors(output_path, final_dict)

    print("Done! The model is now in float16.")

if __name__ == "__main__":
    main()
