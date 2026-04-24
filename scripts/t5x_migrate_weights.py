import sys
import os
import numpy as np
import tensorstore as ts
import orbax.checkpoint
import mlx.core as mx 

def migrate(input_path, output_path): 
    print(f"Loading {input_path}...") 

    checkpointer = orbax.checkpoint.PyTreeCheckpointer()
    raw_tree = checkpointer.restore(input_path)
    
    if 'optimizer' in raw_tree:
        raw_tree = raw_tree['optimizer']['target']
    elif 'target' in raw_tree:
        raw_tree = raw_tree['target']
    elif 'params' in raw_tree:
        raw_tree = raw_tree['params']

    converted_state = {} 

    def extract_tensors(d, prefix=""):
        for k, v in d.items():
            current_key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                if 'kvstore' in v:
                    try:
                        v['kvstore']['driver'] = 'file'
                        base_path = os.path.join(input_path, 'checkpoint')
                        if not os.path.exists(os.path.join(base_path, v['kvstore']['path'])):
                            base_path = input_path
                        
                        v['kvstore']['path'] = os.path.join(base_path, v['kvstore']['path'])
                        np_val = np.array(ts.open(v).result().read().result())
                        converted_state[current_key] = np_val
                        print(f"✔ Transferred: {current_key} (Shape: {np_val.shape})")
                    except Exception as e:
                        print(f"⚠️  Skipped lazy item: {current_key} - {e}")
                else:
                    extract_tensors(v, prefix=current_key)
            else:
                try:
                    np_val = np.array(v)
                    if np_val.dtype.kind in 'iufb':
                        converted_state[current_key] = np_val
                        print(f"✔ Transferred: {current_key} (Shape: {np_val.shape})")
                except Exception:
                    pass

    print("Extracting matrices...") 
    extract_tensors(raw_tree)

    print(f"Saving to {output_path}...") 
    mlx_state = {k: mx.array(v) for k, v in converted_state.items()} 
    mx.save_safetensors(output_path, mlx_state) 
    print("Done!") 

if __name__ == "__main__": 
    import argparse
    parser = argparse.ArgumentParser(description="Weight Migration Script") 
    parser.add_argument("input", help="Input checkpoint path") 
    parser.add_argument("output", help="Output checkpoint path") 
    args = parser.parse_args() 
    migrate(args.input, args.output)