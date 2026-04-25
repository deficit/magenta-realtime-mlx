"""
demo_inference_mlx.py — End-to-end Magenta-RT inference on Apple Silicon (MLX).

Uses native MLX inference without JAX.
+ MockSpectroStream to bypass the TF arm64 SavedModel crash.
"""
import os
import sys

sys.path.insert(0, os.path.abspath('t5x_src'))
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
from magenta_rt import audio as rt_audio
from magenta_rt import spectrostream
from magenta_rt.system import MagentaRTMLX

CHECKPOINT_DIR = os.path.expanduser(
    "~/.cache/magenta_rt/assets/checkpoints/llm_base_x4286_c1860k"
)
OUTPUT_FILE = "output_mlx.wav"
DURATION_S = 4.0


def main():
    print("Initializing MagentaRT (MLX, batch=2, REAL codec)...")
    magenta_rt = MagentaRTMLX(
        tag='base',
        guidance_weight=3.0,   # CFG ON
        temperature=1.1,
        topk=40,
        checkpoint_dir=None,
        lazy=True,
    )

    print("Using zero style vector (skips MusicCoCa download)...")
    style = np.zeros((magenta_rt.config.style_embedding_dim,), dtype=np.float32)

    chunks = []
    state = None
    num_chunks = max(1, round(DURATION_S / magenta_rt.chunk_length))
    print(f"Generating {num_chunks} chunk(s) × {magenta_rt.chunk_length}s ...")

    import time
    start_time = time.time()
    
    for i in range(num_chunks):
        chunk_start = time.time()
        print(f"  Chunk {i+1}/{num_chunks} (MLX compiles on first pass)...")
        chunk, state = magenta_rt.generate_chunk(
            state=state, style=style, seed=42 + i
        )
        chunk_end = time.time()
        print(f"  → shape: {chunk.samples.shape} @ {chunk.sample_rate}Hz (took {chunk_end - chunk_start:.2f}s)")
        chunks.append(chunk)

    end_time = time.time()
    generated = rt_audio.concatenate(chunks)
    generated.write(OUTPUT_FILE)
    print(
        f"\n✅ Done! Saved '{OUTPUT_FILE}' "
        f"({generated.num_samples / generated.sample_rate:.2f}s, "
        f"{generated.sample_rate}Hz, {generated.num_channels}ch)"
    )
    print(f"Total time elapsed: {end_time - start_time:.2f}s")


if __name__ == '__main__':
    main()
