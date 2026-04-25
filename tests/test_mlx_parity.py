"""
test_mlx_parity.py

Numerical parity tests between the JAX/Flaxformer Depthformer and a future
MLX re-implementation.

Requires:
  1. tests/reference_data/jax_reference.npz  (run capture_jax_reference.py first)
  2. An MLX DepthformerModel class exposing .encode() and .forward() methods

Usage:
  pytest tests/test_mlx_parity.py -v
  # or run directly:
  .venv/bin/python3 tests/test_mlx_parity.py
"""
import os
import sys
import numpy as np
import pytest
import ml_dtypes  # for bfloat16 view; install via: pip install ml-dtypes


def _to_f32(arr: np.ndarray) -> np.ndarray:
    """Convert bfloat16 (stored as void |V2 by numpy) to float32."""
    if arr.dtype == np.dtype('|V2'):
        # JAX saves bfloat16 as void; re-interpret as ml_dtypes.bfloat16
        return arr.view(ml_dtypes.bfloat16).astype(np.float32)
    return arr.astype(np.float32)

REFERENCE_FILE = os.path.join(
    os.path.dirname(__file__), "reference_data", "jax_reference.npz"
)

# Tolerances — float32 math on different backends can drift slightly
RTOL_STRICT = 1e-4   # for same-precision recomputations
ATOL_STRICT = 1e-5
RTOL_LOOSE  = 1e-3   # acceptable for bfloat16 or different matmul ordering
ATOL_LOOSE  = 1e-4


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def jax_ref():
    """Load the pre-captured JAX reference tensors."""
    if not os.path.exists(REFERENCE_FILE):
        pytest.skip(
            f"Reference data not found at {REFERENCE_FILE}. "
            "Run tests/capture_jax_reference.py first."
        )
    return dict(np.load(REFERENCE_FILE, allow_pickle=False))


@pytest.fixture(scope="session")
def mlx_model():
    """
    Instantiate and return the MLX Depthformer model with weights loaded.
    """
    try:
        import mlx.core as mx
        from magenta_rt.depthformer.depthformer_mlx import load_model
        weights_path = os.path.join(
            os.path.dirname(__file__), '..', 'llm_base_mlx.safetensors'
        )
        if not os.path.exists(weights_path):
            pytest.skip(f"Weights not found at {weights_path}")
        model = load_model(weights_path)
        return model
    except ImportError:
        pytest.skip("mlx not installed — skipping MLX tests.")


# ---------------------------------------------------------------------------
# Reference data sanity checks (always run, no MLX needed)
# ---------------------------------------------------------------------------

class TestReferenceData:
    """Validate the JAX reference data itself is well-formed."""

    def test_reference_file_exists(self):
        assert os.path.exists(REFERENCE_FILE), (
            f"Missing reference file: {REFERENCE_FILE}\n"
            "Run: .venv_t5x/bin/python3 tests/capture_jax_reference.py"
        )

    def test_required_keys_present(self, jax_ref):
        required = ['encoder_input', 'decoder_input',
                    'encoder_output', 'decoder_logits']
        for key in required:
            assert key in jax_ref, f"Missing key in reference data: {key}"

    def test_encoder_input_shape(self, jax_ref):
        assert jax_ref['encoder_input'].shape[1] == 1006, \
            f"Expected encoder length 1006, got {jax_ref['encoder_input'].shape}"

    def test_decoder_input_shape(self, jax_ref):
        assert jax_ref['decoder_input'].shape[1] == 800, \
            f"Expected decoder length 800, got {jax_ref['decoder_input'].shape}"

    def test_encoder_output_shape(self, jax_ref):
        enc_out = jax_ref['encoder_output']
        batch = jax_ref['encoder_input'].shape[0]
        assert enc_out.shape == (batch, 1006, 768), \
            f"Expected ({batch}, 1006, 768), got {enc_out.shape}"

    def test_decoder_logits_shape(self, jax_ref):
        logits = jax_ref['decoder_logits']
        batch = jax_ref['decoder_input'].shape[0]
        assert logits.ndim == 3, f"Expected 3D logits, got {logits.ndim}D"
        assert logits.shape[0] == batch
        assert logits.shape[1] == 800
        # vocab_size for Depthformer base model checkpoint is 29824
        assert logits.shape[2] == 29824, \
            f"Unexpected vocab size: {logits.shape[2]}"

    def test_encoder_output_finite(self, jax_ref):
        enc = _to_f32(jax_ref['encoder_output'])
        assert np.all(np.isfinite(enc)), \
            "encoder_output contains NaN or Inf"

    def test_decoder_logits_finite(self, jax_ref):
        assert np.all(np.isfinite(jax_ref['decoder_logits'])), \
            "decoder_logits contains NaN or Inf"

    def test_reference_deterministic(self, jax_ref):
        """Check that the reference inputs are consistent with seed=42."""
        rng = np.random.default_rng(42)
        expected_enc = rng.integers(2, 1000, size=jax_ref['encoder_input'].shape,
                                    dtype=np.int32)
        np.testing.assert_array_equal(
            jax_ref['encoder_input'], expected_enc,
            err_msg="encoder_input doesn't match seed=42 — reference may be stale"
        )


# ---------------------------------------------------------------------------
# MLX parity tests (skipped until MLX model is implemented)
# ---------------------------------------------------------------------------

class TestMLXEncoderParity:
    """Compare MLX encoder output to JAX reference."""

    def test_encoder_output_shape(self, jax_ref, mlx_model):
        import mlx.core as mx
        enc_in = mx.array(jax_ref['encoder_input'])
        mlx_enc_out = mlx_model.encode(enc_in)
        assert tuple(mlx_enc_out.shape) == jax_ref['encoder_output'].shape, (
            f"Shape mismatch: MLX {mlx_enc_out.shape} vs "
            f"JAX {jax_ref['encoder_output'].shape}"
        )

    def test_encoder_output_values_strict(self, jax_ref, mlx_model):
        """Strict tolerance — should pass for float32."""
        import mlx.core as mx
        enc_in = mx.array(jax_ref['encoder_input'])
        mlx_enc_out = np.array(mlx_model.encode(enc_in))
        jax_enc_out = _to_f32(jax_ref['encoder_output'])
        np.testing.assert_allclose(
            mlx_enc_out, jax_enc_out,
            rtol=RTOL_STRICT, atol=ATOL_STRICT,
            err_msg="Encoder output differs beyond float32 tolerance"
        )

    def test_encoder_output_values_loose(self, jax_ref, mlx_model):
        """Loose tolerance — acceptable if using bfloat16 internally."""
        import mlx.core as mx
        enc_in = mx.array(jax_ref['encoder_input'])
        mlx_enc_out = np.array(mlx_model.encode(enc_in))
        jax_enc_out = _to_f32(jax_ref['encoder_output'])
        np.testing.assert_allclose(
            mlx_enc_out, jax_enc_out,
            rtol=RTOL_LOOSE, atol=ATOL_LOOSE,
            err_msg="Encoder output differs beyond bfloat16 tolerance"
        )


class TestMLXDecoderLogitParity:
    """Compare MLX decoder logits to JAX reference."""

    def test_logit_shape(self, jax_ref, mlx_model):
        import mlx.core as mx
        enc_in = mx.array(jax_ref['encoder_input'])
        dec_in = mx.array(jax_ref['decoder_input'])
        mlx_logits = mlx_model.forward(enc_in, dec_in)
        assert tuple(mlx_logits.shape) == jax_ref['decoder_logits'].shape, (
            f"Logit shape mismatch: MLX {mlx_logits.shape} vs "
            f"JAX {jax_ref['decoder_logits'].shape}"
        )

    def test_logit_argmax_agreement(self, jax_ref, mlx_model):
        """Top-1 predicted token must match on >95% of positions."""
        import mlx.core as mx
        enc_in = mx.array(jax_ref['encoder_input'])
        dec_in = mx.array(jax_ref['decoder_input'])
        mlx_logits = np.array(mlx_model.forward(enc_in, dec_in))
        jax_logits = jax_ref['decoder_logits']

        mlx_top1 = np.argmax(mlx_logits, axis=-1)
        jax_top1 = np.argmax(jax_logits, axis=-1)
        agreement = np.mean(mlx_top1 == jax_top1)
        assert agreement >= 0.95, (
            f"Top-1 token agreement {agreement:.1%} < 95% — "
            "significant numerical divergence between MLX and JAX models"
        )

    def test_logit_values_strict(self, jax_ref, mlx_model):
        import mlx.core as mx
        enc_in = mx.array(jax_ref['encoder_input'])
        dec_in = mx.array(jax_ref['decoder_input'])
        mlx_logits = np.array(mlx_model.forward(enc_in, dec_in))
        np.testing.assert_allclose(
            mlx_logits, jax_ref['decoder_logits'],
            rtol=RTOL_STRICT, atol=ATOL_STRICT,
        )

    def test_softmax_kl_divergence(self, jax_ref, mlx_model):
        """KL divergence of output distributions should be near zero."""
        import mlx.core as mx
        from scipy.special import softmax
        enc_in = mx.array(jax_ref['encoder_input'])
        dec_in = mx.array(jax_ref['decoder_input'])
        mlx_logits = np.array(mlx_model.forward(enc_in, dec_in))
        jax_logits = jax_ref['decoder_logits']

        # Clamp for numerical stability; compare on subset of positions
        positions_to_check = min(50, mlx_logits.shape[1])
        mlx_probs = softmax(mlx_logits[0, :positions_to_check], axis=-1)
        jax_probs = softmax(jax_logits[0, :positions_to_check], axis=-1)
        kl = np.sum(jax_probs * (np.log(jax_probs + 1e-10) -
                                  np.log(mlx_probs + 1e-10)), axis=-1)
        mean_kl = float(np.mean(kl))
        assert mean_kl < 0.01, (
            f"Mean KL divergence {mean_kl:.4f} exceeds threshold 0.01"
        )


# ---------------------------------------------------------------------------
# Per-module parity tests (to be filled in as MLX modules are implemented)
# ---------------------------------------------------------------------------

class TestMLXLayerNormParity:
    """Test RMSLayerNorm parity if captured as an intermediate."""

    def test_layer_norm_outputs_present(self, jax_ref):
        """Check we captured at least some layer norm intermediates."""
        norm_keys = [k for k in jax_ref.keys()
                     if 'layer_norm' in k or 'norm' in k.lower()]
        # It's OK if none were captured — sow may not have been used
        if not norm_keys:
            pytest.skip("No layer norm intermediates in reference data")
        assert len(norm_keys) > 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import subprocess, sys
    sys.exit(subprocess.call(
        [sys.executable, '-m', 'pytest', __file__, '-v', '--tb=short']
    ))
