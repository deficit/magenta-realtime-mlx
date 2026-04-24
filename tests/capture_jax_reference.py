"""
capture_jax_reference.py

Runs a single, deterministic forward pass through the JAX/Flaxformer
Depthformer model and saves the intermediate tensors to disk.

These tensors serve as ground-truth reference outputs for parity testing
against any future MLX re-implementation.

Captured tensors (saved to tests/reference_data/jax_reference.npz):
  encoder_input   shape (1, 1006) int32   — fixed zero+token input
  decoder_input   shape (1, 800)  int32   — fixed zero input
  encoder_output  shape (1, 1006, 768) f32 — T5 encoder hidden states
  decoder_logits  shape (1, 800, vocab)  f32 — teacher-forced logit pass
  layer_N_enc_out shape (1, 1006, 768) f32 — per-layer encoder outputs (sow)

Run with:
  .venv_t5x/bin/python3 tests/capture_jax_reference.py
"""
import os
import sys
sys.path.insert(0, os.path.abspath('t5x_src'))
sys.path.insert(0, os.path.abspath('.'))

import jax
jax.config.update('jax_platform_name', 'cpu')

import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from magenta_rt.depthformer.model import load_pretrained_model

CHECKPOINT_DIR = os.path.expanduser(
    "~/.cache/magenta_rt/assets/checkpoints/llm_base_x4286_c1860k"
)
OUT_DIR = "tests/reference_data"
OUT_FILE = os.path.join(OUT_DIR, "jax_reference.npz")

# Fixed seed — must never change once reference data is captured
RNG_SEED = 42
# Use batch=1 for simplicity (we're not testing CFG, just numerics)
BATCH_SIZE = 1
ENCODER_LEN = 1006
DECODER_LEN = 800


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Loading Magenta-RT from {CHECKPOINT_DIR}...")
    lengths, _, interactive_model = load_pretrained_model(
        checkpoint_dir=CHECKPOINT_DIR,
        size='base',
        batch_size=BATCH_SIZE,
        num_partitions=1,
    )

    # Pull out the raw Flax module and params from InteractiveModel
    module = interactive_model.model.module   # flaxformer EncoderDecoder
    params = interactive_model.train_state.params

    # ------------------------------------------------------------------ #
    # Fixed, reproducible inputs                                          #
    # ------------------------------------------------------------------ #
    rng = np.random.default_rng(RNG_SEED)
    # Use small token IDs within the codec vocab range [2, 16386)
    encoder_input = rng.integers(2, 1000, size=(BATCH_SIZE, ENCODER_LEN),
                                 dtype=np.int32)
    decoder_input = rng.integers(2, 1000, size=(BATCH_SIZE, DECODER_LEN),
                                 dtype=np.int32)
    encoder_input_jnp = jnp.array(encoder_input)
    decoder_input_jnp = jnp.array(decoder_input)

    print("Capturing encoder output...")
    encoder_output = module.apply(
        {'params': params},
        encoder_input_jnp,
        enable_dropout=False,
        method=module.encode,
    )
    # shape: (BATCH_SIZE, ENCODER_LEN, hidden_dim)
    encoder_output_np = np.array(encoder_output)
    print(f"  encoder_output shape: {encoder_output_np.shape}")

    print("Capturing decoder logits (single teacher-forced pass)...")
    # Full encoder+decoder forward: returns logits [batch, dec_len, vocab]
    logits = module.apply(
        {'params': params},
        encoder_input_jnp,
        decoder_input_jnp,
        decoder_input_jnp,   # decoder_target_tokens (same as input for logits)
        enable_dropout=False,
        decode=False,
    )
    # Flaxformer returns a tuple if mutable collections are requested;
    # when called directly it returns the logits array.
    if isinstance(logits, tuple):
        logits = logits[0]
    logits_np = np.array(logits)
    print(f"  decoder_logits shape:  {logits_np.shape}")

    # ------------------------------------------------------------------ #
    # Capture per-layer encoder hidden states via Flax sow/capture        #
    # ------------------------------------------------------------------ #
    print("Capturing per-layer encoder hidden states...")
    _, state = module.apply(
        {'params': params},
        encoder_input_jnp,
        enable_dropout=False,
        method=module.encode,
        mutable=['intermediates'],
        capture_intermediates=True,  # records all values sow'd as intermediates
    )
    layer_outputs = {}
    intermediates = state.get('intermediates', {})
    # Flatten any nested intermediate dict into layer_N_* keys
    def _flatten(d, prefix=''):
        for k, v in d.items():
            key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
            if isinstance(v, dict):
                _flatten(v, key)
            elif hasattr(v, '__iter__') and not isinstance(v, (str, bytes)):
                # intermediates are stored as tuples of arrays
                for i, arr in enumerate(v):
                    if hasattr(arr, 'shape'):
                        layer_outputs[f"{key}_{i}"] = np.array(arr)
    _flatten(intermediates)
    print(f"  Captured {len(layer_outputs)} intermediate tensors")

    # ------------------------------------------------------------------ #
    # Save everything                                                      #
    # ------------------------------------------------------------------ #
    save_dict = {
        'encoder_input':  encoder_input,
        'decoder_input':  decoder_input,
        'encoder_output': encoder_output_np,
        'decoder_logits': logits_np,
    }
    save_dict.update(layer_outputs)

    np.savez_compressed(OUT_FILE, **save_dict)
    print(f"\n✅ Saved {len(save_dict)} arrays to '{OUT_FILE}'")
    print("   Keys:")
    for k, v in save_dict.items():
        arr = np.asarray(v)
        print(f"     {k:50s} {str(arr.shape):25s} {arr.dtype}")


if __name__ == '__main__':
    main()
