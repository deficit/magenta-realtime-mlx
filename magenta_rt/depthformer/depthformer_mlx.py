"""
depthformer_mlx.py — Native MLX implementation of the Magenta-RT Depthformer.

This module re-implements the Flaxformer Depthformer architecture using Apple's
MLX framework for efficient inference on Apple Silicon. The parameter naming
matches `llm_base_mlx.safetensors` exactly so weights can be loaded directly
via mlx.nn.Module.load_weights().

Architecture (base):
  - Token embedder: (29824, 768) — shared encoder/decoder
  - Encoder: 12 layers × {RMSNorm → MHA(12h, 64d) → RMSNorm → GatedGeLU(768→2048)}
  - Temporal decoder: 20 layers × {RMSNorm → MHA → RMSNorm → CrossAttn → RMSNorm → GatedGeLU}
     + relative position bias (12, 128)
  - Depth decoder: 4 layers × {RMSNorm → MHA → RMSNorm → GatedGeLU}
     + relative position bias (12, 16)
  - Decoder norm + logits dense (768 → 29824)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import mlx.core as mx
import mlx.nn as nn


# ===========================================================================
# Configuration
# ===========================================================================

@dataclass
class DepthformerConfig:
    """Configuration for Depthformer base model."""
    vocab_size: int = 29824
    d_model: int = 768
    d_ff: int = 2048
    num_heads: int = 12
    head_dim: int = 64
    num_encoder_layers: int = 12
    num_temporal_layers: int = 20
    num_depth_layers: int = 4
    num_levels: int = 16          # RVQ depth (Q)
    num_encoder_levels: int = 1   # encoder doesn't pool RVQ levels
    temporal_relpos_buckets: int = 128
    temporal_max_distance: int = 128
    depth_relpos_buckets: int = 16
    depth_max_distance: int = 16
    dtype: mx.Dtype = mx.float32


# ===========================================================================
# Building blocks
# ===========================================================================

class RMSNorm(nn.Module):
    """T5-style RMS layer norm (no bias, no mean-centering)."""
    def __init__(self, dims: int):
        super().__init__()
        self.scale = mx.ones((dims,))

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        x = x.astype(mx.float32)
        rms = mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)
        return (x * rms * self.scale).astype(dtype)


class MultiHeadAttention(nn.Module):
    """Multi-head attention matching Flaxformer's DenseGeneral layout.

    Weight shapes: query/key/value.kernel = (d_model, d_model)
                   out.kernel             = (d_model, d_model)
    The kernels are stored flat (d_model, d_model) and we reshape to
    (d_model, num_heads, head_dim) internally for the attention computation.
    """
    def __init__(self, d_model: int, num_heads: int, head_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.query = DenseKernel(d_model, num_heads * head_dim)
        self.key = DenseKernel(d_model, num_heads * head_dim)
        self.value = DenseKernel(d_model, num_heads * head_dim)
        self.out = DenseKernel(num_heads * head_dim, d_model)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        kv_source: Optional[mx.array] = None,
        relpos_bias: Optional[mx.array] = None,
        cache: Optional[tuple[mx.array, mx.array]] = None,
    ):
        B, L, _ = x.shape
        kv = kv_source if kv_source is not None else x

        # Only compute k, v if not cached (for cross-attention)
        if cache is not None and kv_source is not None and cache[0] is not None:
            k, v = cache
        else:
            k = self.key(kv).reshape(B, kv.shape[1], self.num_heads, self.head_dim)
            v = self.value(kv).reshape(B, kv.shape[1], self.num_heads, self.head_dim)

        q = self.query(x).reshape(B, L, self.num_heads, self.head_dim)

        if cache is not None:
            if kv_source is None:
                # Self-attention: append to cache
                if cache[0] is not None:
                    k_cache, v_cache = cache
                    k = mx.concatenate([k_cache, k], axis=1)
                    v = mx.concatenate([v_cache, v], axis=1)
                cache = (k, v)
            else:
                # Cross-attention: cache is static once computed
                cache = (k, v)

        # (B, H, L, S)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        # T5 does not apply 1/sqrt(d_k) scaling to attention scores
        attn = q @ k.transpose(0, 1, 3, 2)

        if relpos_bias is not None:
            attn = attn + relpos_bias

        if mask is not None:
            attn = mx.where(mask, attn, mx.array(float('-inf')))

        attn = mx.softmax(attn, axis=-1)
        out = attn @ v  # (B, H, L, head_dim)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        
        if cache is not None:
            return self.out(out), cache
        return self.out(out)


class DenseKernel(nn.Module):
    """Linear layer with kernel matching Flax DenseGeneral (no bias)."""
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.kernel = mx.zeros((d_in, d_out))

    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.kernel


class GatedGeLUMLP(nn.Module):
    """Gated GeLU MLP matching T5's wi_0 / wi_1 / wo structure.

    out = wo(gelu(wi_0(x)) * wi_1(x))
    """
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.wi_0 = DenseKernel(d_model, d_ff)
        self.wi_1 = DenseKernel(d_model, d_ff)
        self.wo = DenseKernel(d_ff, d_model)

    def __call__(self, x: mx.array) -> mx.array:
        return self.wo(nn.gelu(self.wi_0(x)) * self.wi_1(x))


class RelativePositionBias(nn.Module):
    """T5-style learned relative position bias.

    Stores rel_embedding of shape (num_heads, num_buckets) and computes
    a bias matrix of shape (1, num_heads, query_len, key_len).
    """
    def __init__(self, num_heads: int, num_buckets: int, max_distance: int):
        super().__init__()
        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.rel_embedding = mx.zeros((num_heads, num_buckets))

    def __call__(self, query_len: int, key_len: int, offset: int = 0) -> mx.array:
        # Compute relative position indices
        context_pos = mx.arange(offset, offset + query_len)[:, None]
        memory_pos = mx.arange(key_len)[None, :]
        relative_pos = memory_pos - context_pos  # (Q, K)

        # Bidirectional bucketing (T5 style)
        rp_bucket = self._relative_position_bucket(relative_pos)
        # Gather: rel_embedding is (H, num_buckets), index by rp_bucket (Q, K)
        bias = self.rel_embedding[:, rp_bucket]  # (H, Q, K) via fancy indexing
        return bias[None, :, :, :]  # (1, H, Q, K)

    def _relative_position_bucket(self, relative_position: mx.array) -> mx.array:
        """Maps relative position to bucket index (T5 bidirectional scheme)."""
        num_buckets = self.num_buckets
        ret = mx.zeros(relative_position.shape, dtype=mx.int32)
        n = -relative_position

        num_buckets //= 2
        ret = ret + mx.where(n < 0, num_buckets, 0).astype(mx.int32)
        n = mx.abs(n)

        max_exact = num_buckets // 2
        is_small = n < max_exact
        # Logarithmic bucketing for large distances
        val_if_large = max_exact + (
            mx.log(n.astype(mx.float32) / max_exact + 1e-6)
            / mx.log(mx.array(float(self.max_distance) / max_exact + 1e-6))
            * (num_buckets - max_exact)
        ).astype(mx.int32)
        val_if_large = mx.minimum(val_if_large, mx.array(num_buckets - 1))
        ret = ret + mx.where(is_small, n, val_if_large).astype(mx.int32)
        return ret


# ===========================================================================
# Transformer layers
# ===========================================================================

class EncoderLayer(nn.Module):
    """Single T5 encoder layer: pre-norm MHA + pre-norm GatedGeLU MLP."""
    def __init__(self, cfg: DepthformerConfig):
        super().__init__()
        self.pre_attention_layer_norm = RMSNorm(cfg.d_model)
        self.attention = MultiHeadAttention(cfg.d_model, cfg.num_heads, cfg.head_dim)
        self.pre_mlp_layer_norm = RMSNorm(cfg.d_model)
        self.mlp = GatedGeLUMLP(cfg.d_model, cfg.d_ff)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        h = self.pre_attention_layer_norm(x)
        x = x + self.attention(h, mask=mask)
        h = self.pre_mlp_layer_norm(x)
        x = x + self.mlp(h)
        return x


class TemporalDecoderLayer(nn.Module):
    """Single temporal decoder layer: self-attn + cross-attn + MLP."""
    def __init__(self, cfg: DepthformerConfig):
        super().__init__()
        self.pre_self_attention_layer_norm = RMSNorm(cfg.d_model)
        self.self_attention = MultiHeadAttention(cfg.d_model, cfg.num_heads, cfg.head_dim)
        self.pre_cross_attention_layer_norm = RMSNorm(cfg.d_model)
        self.encoder_decoder_attention = MultiHeadAttention(cfg.d_model, cfg.num_heads, cfg.head_dim)
        self.pre_mlp_layer_norm = RMSNorm(cfg.d_model)
        self.mlp = GatedGeLUMLP(cfg.d_model, cfg.d_ff)

    def __call__(
        self,
        x: mx.array,
        encoded: Optional[mx.array] = None,
        self_attn_mask: Optional[mx.array] = None,
        cross_attn_mask: Optional[mx.array] = None,
        relpos_bias: Optional[mx.array] = None,
        cache: Optional[tuple[tuple[mx.array, mx.array], tuple[mx.array, mx.array]]] = None,
    ):
        # Self-attention
        h = self.pre_self_attention_layer_norm(x)
        if cache is not None:
            self_attn_out, self_cache = self.self_attention(
                h, mask=self_attn_mask, relpos_bias=relpos_bias, cache=cache[0]
            )
            x = x + self_attn_out
        else:
            x = x + self.self_attention(h, mask=self_attn_mask, relpos_bias=relpos_bias)
            
        # Cross-attention (only if encoder outputs are provided)
        cross_cache = None
        if encoded is not None:
            h = self.pre_cross_attention_layer_norm(x)
            if cache is not None:
                cross_attn_out, cross_cache = self.encoder_decoder_attention(
                    h, kv_source=encoded, mask=cross_attn_mask, cache=cache[1]
                )
                x = x + cross_attn_out
            else:
                x = x + self.encoder_decoder_attention(h, kv_source=encoded, mask=cross_attn_mask)
                
        # MLP
        h = self.pre_mlp_layer_norm(x)
        x = x + self.mlp(h)
        
        if cache is not None:
            return x, (self_cache, cross_cache)
        return x


class DepthDecoderLayer(nn.Module):
    """Single depth decoder layer: self-attn + MLP (no cross-attention)."""
    def __init__(self, cfg: DepthformerConfig):
        super().__init__()
        self.pre_self_attention_layer_norm = RMSNorm(cfg.d_model)
        self.self_attention = MultiHeadAttention(cfg.d_model, cfg.num_heads, cfg.head_dim)
        self.pre_mlp_layer_norm = RMSNorm(cfg.d_model)
        self.mlp = GatedGeLUMLP(cfg.d_model, cfg.d_ff)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        relpos_bias: Optional[mx.array] = None,
        cache: Optional[tuple[mx.array, mx.array]] = None,
    ):
        h = self.pre_self_attention_layer_norm(x)
        if cache is not None:
            self_attn_out, cache_out = self.self_attention(h, mask=mask, relpos_bias=relpos_bias, cache=cache)
            x = x + self_attn_out
        else:
            x = x + self.self_attention(h, mask=mask, relpos_bias=relpos_bias)
            
        h = self.pre_mlp_layer_norm(x)
        x = x + self.mlp(h)
        
        if cache is not None:
            return x, cache_out
        return x


class SinusoidalPositionEmbedder(nn.Module):
    """Fixed sinusoidal position embedding to match Flaxformer FixedEmbed."""
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        self.d_model = d_model
        # Use simple numpy to create exactly matching sinusoidal features
        import numpy as np
        min_scale = 1.0
        max_scale = 10000.0
        pe = np.zeros((max_len, d_model), dtype=np.float32)
        position = np.arange(0, max_len)[:, np.newaxis]
        scale_factor = -np.log(max_scale / min_scale) / (d_model // 2 - 1)
        div_term = min_scale * np.exp(np.arange(0, d_model // 2) * scale_factor)
        pe[:, :d_model // 2] = np.sin(position * div_term)
        pe[:, d_model // 2:2 * (d_model // 2)] = np.cos(position * div_term)
        # Store as un-trainable array instead of variable to avoid it showing up in parameters
        self.pe = mx.array(pe)

    def __call__(self, positions: mx.array) -> mx.array:
        return self.pe[positions]


# ===========================================================================
# Full model
# ===========================================================================

class DepthformerMLX(nn.Module):
    """Complete Depthformer encoder-decoder model in MLX.

    Weight key naming matches the safetensors file exactly:
      token_embedder.embedding
      encoder.encoder_norm.scale
      encoder.layers_N.{attention,mlp,...}
      decoder.decoder.temporal_decoder.layers_N.{self_attention,encoder_decoder_attention,mlp,...}
      decoder.decoder.temporal_decoder.relpos_bias.rel_embedding
      decoder.decoder.depth_decoder.depth_layers_N.{self_attention,mlp,...}
      decoder.decoder.depth_decoder.relpos_bias_depth.rel_embedding
      decoder.decoder_norm.scale
      decoder.logits_dense.kernel
    """

    def __init__(self, cfg: Optional[DepthformerConfig] = None):
        super().__init__()
        if cfg is None:
            cfg = DepthformerConfig()
        self.cfg = cfg

        # Shared token embedder
        self.token_embedder = TokenEmbedder(cfg.vocab_size, cfg.d_model)

        # Encoder
        self.encoder = Encoder(cfg)

        # Decoder (nested to match weight key structure)
        self.decoder = Decoder(cfg)

    def encode(self, encoder_input_tokens: mx.array) -> mx.array:
        """Run encoder: embed tokens + transformer layers.

        The encoder is a standard T5 encoder (NOT DepthformerEncoder).
        It processes the raw token sequence without RVQ pooling.

        Args:
            encoder_input_tokens: (B, seq_len) int32 token IDs.

        Returns:
            Encoder hidden states (B, seq_len, d_model).
        """
        # Embed tokens
        embedded = self.token_embedder(encoder_input_tokens)  # (B, L, D)
        
        # Add positional embedding
        positions = mx.arange(embedded.shape[1])[None, :]
        pos_emb = self.encoder.position_embedder(positions)
        embedded = embedded + pos_emb

        # Build padding mask from tokens: (B, 1, L, L)
        token_mask = (encoder_input_tokens > 0)  # (B, L)
        encoder_mask = token_mask[:, None, None, :] * token_mask[:, None, :, None]

        return self.encoder(embedded, mask=encoder_mask)

    def forward(
        self,
        encoder_input_tokens: mx.array,
        decoder_input_tokens: mx.array,
    ) -> mx.array:
        """Full teacher-forced forward pass → logits.

        Args:
            encoder_input_tokens: (B, enc_len) int32
            decoder_input_tokens: (B, T*Q_dec) int32

        Returns:
            logits: (B, T*Q_dec, vocab_size) float32
        """
        encoded = self.encode(encoder_input_tokens)
        return self.decoder(decoder_input_tokens, encoded, self.token_embedder, self.cfg)

    def generate(
        self,
        encoder_input_tokens: mx.array,
        max_decode_steps: int,
        guidance_weight: float = 3.0,
        temperature: float = 1.1,
        topk: int = 40,
    ) -> mx.array:
        """Autoregressive generation with Classifier-Free Guidance.
        
        Args:
            encoder_input_tokens: (2, enc_len) containing [pos, neg] prompts.
            max_decode_steps: Total number of tokens to generate (T * Q).
            
        Returns:
            generated_tokens: (1, max_decode_steps) int32
        """
        B = 2  # CFG batch size
        Q = self.cfg.num_levels
        
        # 1. Encode prompts
        encoded = self.encode(encoder_input_tokens)  # (2, enc_len, D)
        
        # 2. Initialize generation state
        # The decoder input starts with a single 0 (PAD) token
        current_token = mx.zeros((B, 1), dtype=mx.int32)
        
        temporal_cache = [
            (
                (mx.zeros((B, 0, self.cfg.num_heads, self.cfg.head_dim)),
                 mx.zeros((B, 0, self.cfg.num_heads, self.cfg.head_dim))),
                (None, None) # Cross-attention cache
            ) for _ in range(self.cfg.num_temporal_layers)
        ]
        
        depth_cache = [
            (mx.zeros((B, 0, self.cfg.num_heads, self.cfg.head_dim)),
             mx.zeros((B, 0, self.cfg.num_heads, self.cfg.head_dim)))
            for _ in range(self.cfg.num_depth_layers)
        ]
        
        prev_q_embeddings = []
        generated_tokens = []
        
        for step in range(max_decode_steps):
            q_index = step % Q
            
            # Embed current token
            embedded = self.token_embedder(current_token)  # (B, 1, D)
            
            if q_index == 0:
                # Start of a new frame: run temporal decoder
                if step == 0:
                    # For the very first frame, padding ensures the first temporal input is just edge-padded 0s.
                    # We can simulate this by passing the embedding of the 0 token.
                    temporal_input = embedded
                else:
                    # Mean pool the embeddings of the previous Q tokens
                    temporal_input = mx.mean(mx.stack(prev_q_embeddings, axis=1), axis=1, keepdims=True)  # (B, 1, D)
                
                # Clear prev_q_embeddings for the next frame
                prev_q_embeddings = []
                
                # Run temporal decoder
                current_temporal_context, temporal_cache = self.decoder.decoder.temporal_decoder(
                    temporal_input, encoded, cache=temporal_cache
                )
                
                # Depth input for q=0 is the temporal context
                depth_input = current_temporal_context
                
                # Reset depth cache for the new frame
                depth_cache = [
                    (mx.zeros((B, 0, self.cfg.num_heads, self.cfg.head_dim)),
                     mx.zeros((B, 0, self.cfg.num_heads, self.cfg.head_dim)))
                    for _ in range(self.cfg.num_depth_layers)
                ]
            else:
                # Depth input for q>0 is the embedding of the previous token
                depth_input = embedded
                
            # Add to previous embeddings (we store the embedding of the token that just entered the depth decoder)
            # Wait, the formulation says `[temporal_context, emb[1:, :-1]]`.
            # This means `emb[0]` is NOT used for depth input. `emb` at q=1 is the token generated at q=0.
            # So `depth_input` is exactly correct.
            # We just need to save the embedding of the token generated at this step for the temporal mean-pooling.
            
            # Run depth decoder
            depth_out, depth_cache = self.decoder.decoder.depth_decoder(
                depth_input, cache=depth_cache
            )
            
            # Norm and logits
            pre_logits = self.decoder.decoder_norm(depth_out)  # (B, 1, D)
            logits = self.decoder.logits_dense(pre_logits)     # (B, 1, V)
            
            # Apply CFG: logits[0] is pos, logits[1] is neg
            pos_logits = logits[0:1, 0, :]
            neg_logits = logits[1:2, 0, :]
            cfg_logits = neg_logits + guidance_weight * (pos_logits - neg_logits)
            
            # Sample
            if temperature == 0.0:
                next_token = mx.argmax(cfg_logits, axis=-1, keepdims=True)
            else:
                cfg_logits = cfg_logits / temperature
                if topk > 0:
                    # Top-k sampling
                    indices = mx.argpartition(-cfg_logits, kth=topk - 1, axis=-1)[:, :topk]
                    # Create a mask for values not in topk
                    mask = mx.ones_like(cfg_logits) * float('-inf')
                    mask[0, indices[0]] = cfg_logits[0, indices[0]]
                    next_token = mx.random.categorical(mask, num_samples=1)
                else:
                    next_token = mx.random.categorical(cfg_logits, num_samples=1)
            
            # We generated the token for this step.
            # We need to save its embedding to `prev_q_embeddings` so it can be pooled for the next temporal step.
            # Wait, `prev_q_embeddings` needs the embeddings of the tokens generated in this frame.
            next_embedded = self.token_embedder(next_token)
            
            # Broadcast next_token to (B, 1) to feed into the next step
            current_token = mx.repeat(next_token, B, axis=0)
            
            # For pooling, we use the embedding of the generated token. Wait, T5 teacher forcing uses the targets!
            # Since we are autoregressive, the target is the generated token.
            # Both positive and negative paths need the same token for the next step, so we use `current_token`.
            prev_q_embeddings.append(self.token_embedder(current_token)[:, 0, :])
            
            generated_tokens.append(next_token[0, 0].item())
            
        return mx.array([generated_tokens], dtype=mx.int32)


class TokenEmbedder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = mx.zeros((vocab_size, d_model))

    def __call__(self, tokens: mx.array) -> mx.array:
        return self.embedding[tokens]


class Encoder(nn.Module):
    """T5 encoder stack."""
    def __init__(self, cfg: DepthformerConfig):
        super().__init__()
        self.position_embedder = SinusoidalPositionEmbedder(cfg.d_model)
        self.layers = [EncoderLayer(cfg) for _ in range(cfg.num_encoder_layers)]
        self.encoder_norm = RMSNorm(cfg.d_model)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        for layer in self.layers:
            x = layer(x, mask=mask)
        return self.encoder_norm(x)


class Decoder(nn.Module):
    """Depthformer decoder: temporal decoder stack → depth decoder stack → logits.

    Nesting matches the safetensors key prefix: decoder.decoder.temporal_decoder.*
    """
    def __init__(self, cfg: DepthformerConfig):
        super().__init__()
        self.decoder = DecoderInner(cfg)
        self.decoder_norm = RMSNorm(cfg.d_model)
        self.logits_dense = DenseKernel(cfg.d_model, cfg.vocab_size)

    def __call__(
        self,
        decoder_input_tokens: mx.array,
        encoded: mx.array,
        token_embedder: TokenEmbedder,
        cfg: DepthformerConfig,
    ) -> mx.array:
        B, TQ = decoder_input_tokens.shape
        T = TQ // cfg.num_levels

        # Embed decoder tokens
        embedded = token_embedder(decoder_input_tokens)  # (B, T*Q, D)

        # Build causal mask for decoder: (B, 1, T*Q, T*Q)
        causal_mask = mx.tril(mx.ones((TQ, TQ)))[None, None, :, :]

        # Encoder-decoder mask: (B, 1, T*Q, enc_len)
        enc_len = encoded.shape[1]
        cross_mask = mx.ones((B, 1, TQ, enc_len))

        pre_logits = self.decoder(
            embedded, encoded, causal_mask, cross_mask, cfg
        )
        pre_logits = self.decoder_norm(pre_logits)
        return self.logits_dense(pre_logits)


class DecoderInner(nn.Module):
    """Inner decoder containing temporal + depth stacks."""
    def __init__(self, cfg: DepthformerConfig):
        super().__init__()
        self.temporal_decoder = TemporalDecoder(cfg)
        self.depth_decoder = DepthDecoder(cfg)

    def __call__(
        self,
        embedded: mx.array,
        encoded: mx.array,
        causal_mask: mx.array,
        cross_mask: mx.array,
        cfg: DepthformerConfig,
    ) -> mx.array:
        B, TQ, D = embedded.shape
        Q = cfg.num_levels
        T = TQ // Q

        # === Temporal decoder ===
        # _to_temporal_embedded_inputs: pad, reshape to (B, T+1, Q, D), take :-1
        padded = mx.pad(embedded, [(0, 0), (Q - 1, 1), (0, 0)], mode='edge')
        temporal_input = padded.reshape(B, -1, Q, D)[:, :-1]
        temporal_input = mx.mean(temporal_input, axis=2)  # (B, T, D)

        # Temporal causal mask: (B, 1, T, T)
        temporal_mask = causal_mask[:, :, ::Q, ::Q]

        # Cross-attention mask: slice for encoder levels
        temporal_cross_mask = cross_mask[:, :, Q - 1::Q, :]

        temporal_context = self.temporal_decoder(
            temporal_input, encoded, temporal_mask, temporal_cross_mask
        )

        # === Depth decoder ===
        # Build depth inputs from temporal context + shifted embeddings
        depth_input = _build_depth_input(temporal_context, embedded, Q)  # (B*T, Q, D)

        # Depth causal mask: (1, 1, Q, Q) — shared across all B*T
        depth_mask = mx.tril(mx.ones((Q, Q)))[None, None, :, :]

        depth_output = self.depth_decoder(depth_input, depth_mask)  # (B*T, Q, D)

        # Reshape back: (B*T, Q, D) → (B, T*Q, D)
        return depth_output.reshape(B, T * Q, D)


class TemporalDecoder(nn.Module):
    """Temporal decoder stack with relative position bias."""
    def __init__(self, cfg: DepthformerConfig):
        super().__init__()
        self.layers = [TemporalDecoderLayer(cfg) for _ in range(cfg.num_temporal_layers)]
        self.relpos_bias = RelativePositionBias(cfg.num_heads, cfg.temporal_relpos_buckets, cfg.temporal_max_distance)

    def __call__(
        self,
        x: mx.array,
        encoded: mx.array,
        self_attn_mask: Optional[mx.array] = None,
        cross_attn_mask: Optional[mx.array] = None,
        cache: Optional[list] = None,
    ):
        Q_len = x.shape[1]
        if cache is not None and cache[0][0][0] is not None:
            offset = cache[0][0][0].shape[1]
            K_len = offset + Q_len
        else:
            offset = 0
            K_len = Q_len

        bias = self.relpos_bias(Q_len, K_len, offset=offset)
        
        new_cache = []
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None
            out = layer(x, encoded=encoded, self_attn_mask=self_attn_mask,
                      cross_attn_mask=cross_attn_mask, relpos_bias=bias, cache=layer_cache)
            if cache is not None:
                x, c = out
                new_cache.append(c)
            else:
                x = out
                
        if cache is not None:
            return x, new_cache
        return x


class DepthDecoder(nn.Module):
    """Depth decoder stack with relative position bias."""
    def __init__(self, cfg: DepthformerConfig):
        super().__init__()
        self.depth_layers = [DepthDecoderLayer(cfg) for _ in range(cfg.num_depth_layers)]
        self.relpos_bias_depth = RelativePositionBias(cfg.num_heads, cfg.depth_relpos_buckets, cfg.depth_max_distance)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[list] = None,
    ):
        Q_len = x.shape[1]
        if cache is not None and cache[0][0] is not None:
            offset = cache[0][0].shape[1]
            K_len = offset + Q_len
        else:
            offset = 0
            K_len = Q_len

        bias = self.relpos_bias_depth(Q_len, K_len, offset=offset)
        
        new_cache = []
        for i, layer in enumerate(self.depth_layers):
            layer_cache = cache[i] if cache is not None else None
            out = layer(x, mask=mask, relpos_bias=bias, cache=layer_cache)
            if cache is not None:
                x, c = out
                new_cache.append(c)
            else:
                x = out
                
        if cache is not None:
            return x, new_cache
        return x


# ===========================================================================
# Helper functions
# ===========================================================================

def _build_depth_input(
    temporal_context: mx.array,
    embedded: mx.array,
    num_levels: int,
) -> mx.array:
    """Build depth decoder input from temporal context + shifted embeddings.

    Matches _to_depth_embedded_inputs from modules.py.

    Args:
        temporal_context: (B, T, D) — output of temporal decoder
        embedded:         (B, T*Q, D) — token embeddings
        num_levels:       Q

    Returns:
        depth_input: (B*T, Q, D)
    """
    Q = num_levels
    B, TQ, D = embedded.shape

    # Pad embedded with edge values
    padded = mx.pad(embedded, [(0, 0), (Q - 1, 1), (0, 0)], mode='edge')
    # Reshape to (B, T+1, Q, D) and take the first Q-1 of each group (shifted)
    reshaped = padded.reshape(B, -1, Q, D)

    # temporal_context: (B, T, D) → (B, T, 1, D)
    tc = temporal_context[:, :, None, :]

    # depth input = [temporal_context, emb[1:, :-1]] for each time step
    depth_embedded = mx.concatenate(
        [tc, reshaped[:, 1:, :-1, :]], axis=2
    )  # (B, T, Q, D)

    return depth_embedded.reshape(-1, Q, D)  # (B*T, Q, D)


# ===========================================================================
# Loading weights
# ===========================================================================

def load_model(weights_path: str, cfg: Optional[DepthformerConfig] = None) -> DepthformerMLX:
    """Load a DepthformerMLX model from safetensors weights.

    Args:
        weights_path: Path to llm_base_mlx.safetensors
        cfg: Optional config override (defaults to base config)

    Returns:
        Model with loaded weights, ready for inference.
    """
    import re

    model = DepthformerMLX(cfg)
    weights = mx.load(weights_path)

    # Remap safetensors keys to MLX module paths:
    #   layers_N  →  layers.N     (encoder, temporal decoder)
    #   depth_layers_N  →  depth_layers.N   (depth decoder)
    remapped = {}
    for key, value in weights.items():
        new_key = re.sub(r'layers_(\d+)', r'layers.\1', key)
        new_key = re.sub(r'depth_layers\.(\d+)', r'depth_layers.\1', new_key)
        remapped[new_key] = value

    model.load_weights(list(remapped.items()), strict=False)
    mx.eval(model.parameters())
    return model
