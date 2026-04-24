"""
demo_inference.py — End-to-end Magenta-RT inference on Apple Silicon (CPU/JAX).

Uses real LLM (t5x InteractiveModel, batch_size=2 as required for CFG)
+ MockSpectroStream to bypass the TF arm64 SavedModel crash.
"""
import os
import sys

sys.path.insert(0, os.path.abspath('t5x_src'))
sys.path.insert(0, os.path.abspath('.'))

import jax
jax.config.update('jax_platform_name', 'cpu')

import numpy as np
from magenta_rt import audio as rt_audio
from magenta_rt import spectrostream
from magenta_rt.system import MagentaRTT5X

CHECKPOINT_DIR = os.path.expanduser(
    "~/.cache/magenta_rt/assets/checkpoints/llm_base_x4286_c1860k"
)
OUTPUT_FILE = "output.wav"
DURATION_S = 4.0


class MagentaRTMockCodec(MagentaRTT5X):
    """MagentaRTT5X with MockSpectroStream — bypasses TF arm64 SavedModel crash."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._codec = spectrostream.MockSpectroStream(
            spectrostream.SpectroStreamConfiguration(
                sample_rate=self._codec.sample_rate,
                num_channels=self._codec.num_channels,
                frame_rate=self._codec.frame_rate,
                rvq_codebook_size=self._codec.config.rvq_codebook_size,
                rvq_depth=self._codec.config.rvq_depth,
            )
        )


def main():
    print("Initializing MagentaRT (real LLM, batch=2, mock codec)...")
    magenta_rt = MagentaRTMockCodec(
        tag='base',
        guidance_weight=3.0,   # CFG ON — requires batch=2 (the default)
        temperature=1.1,
        topk=40,
        device=None,           # → batch_size=2, num_partitions=1 (default)
        checkpoint_dir=CHECKPOINT_DIR,
        lazy=True,
    )

    print("Using zero style vector (skips MusicCoCa download)...")
    style = np.zeros((magenta_rt.config.style_embedding_dim,), dtype=np.float32)

    chunks = []
    state = None
    num_chunks = max(1, round(DURATION_S / magenta_rt.chunk_length))
    print(f"Generating {num_chunks} chunk(s) × {magenta_rt.chunk_length}s ...")

    for i in range(num_chunks):
        print(f"  Chunk {i+1}/{num_chunks} (JIT compiles on first pass)...")
        chunk, state = magenta_rt.generate_chunk(
            state=state, style=style, seed=42 + i
        )
        print(f"  → shape: {chunk.samples.shape} @ {chunk.sample_rate}Hz")
        chunks.append(chunk)

    generated = rt_audio.concatenate(chunks)
    generated.write(OUTPUT_FILE)
    print(
        f"\n✅ Done! Saved '{OUTPUT_FILE}' "
        f"({generated.num_samples / generated.sample_rate:.2f}s, "
        f"{generated.sample_rate}Hz, {generated.num_channels}ch)"
    )


if __name__ == '__main__':
    main()
