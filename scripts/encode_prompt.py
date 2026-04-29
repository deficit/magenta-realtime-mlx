import os
import sys
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

from magenta_rt.musiccoca import MusicCoCaV212F

def main():
    if len(sys.argv) < 3:
        print("Usage: python encode_prompt.py <prompt_text> <output_npy_path>")
        sys.exit(1)
        
    prompt_text = sys.argv[1]
    output_path = sys.argv[2]
    
    print(f"Encoding prompt: '{prompt_text}'")
    musiccoca = MusicCoCaV212F(lazy=False)
    style_embeddings = musiccoca.embed_batch_text([prompt_text])
    style = style_embeddings[0]
    
    np.save(output_path, style)
    print(f"Saved style embedding to {output_path}")

if __name__ == "__main__":
    main()
