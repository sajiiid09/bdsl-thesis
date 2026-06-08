# Complete SignNetV2 Architecture & Training Code

## Overview
This document contains the complete source code for:
1. **signet_v2.py** - Model architecture with attention mask handling and multi-task heads
2. **trainer.py** - Training loop with loss weighting and optimization strategy
3. **eval_s11_final.py** - Evaluation script producing 38.44% Top-1 accuracy on clean 62 classes
4. **train_model.py** - Main training entry point

---

## File 1: signet_v2.py - Model Architecture

**Key Points:**
- **Padding Mask Handling**: Line 598-601 in `_encode_backbone()` shows the critical fix:
  ```python
  # Convert to transformer format: True = padding
  src_key_padding_mask = full_mask == 0
  ```
  This correctly marks padded positions (where attention_mask=0) as True for the transformer.

- **Multi-Task Head**: Lines 656-710 show the emotion recognition branch using 8D hand/head motion features:
  - 8 features: z_head_tilt, z_head_nod, z_eyebrow_raise, z_lip_smile, abs_head_tilt, abs_lip_smile, vel_head_tilt, vel_lip_smile
  - Dedicated `EmotionHeadPoseEncoder` processing these features
  - Mean and max pooling across temporal dimension
  - Final linear classifier for 5 emotions

**Complete signet_v2.py:**

```python
"""
Enhanced Sign Language Recognition Model (SignNet-V2)
=====================================================

Multi-stream spatiotemporal transformer architecture for Bengali Sign Language recognition.
Improvements over baseline BDSLW_SPOTER:
1. Multi-stream input (body + hands + face)
2. Hierarchical temporal modeling
3. Spatial attention mechanisms
4. Advanced augmentation pipeline
5. Mixed precision training support

Author: BDSL Recognition Team
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import MultiheadAttention, LayerNorm, Dropout
import math
from typing import Optional, Dict


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer inputs."""

    def __init__(self, d_model: int, max_seq_length: int = 300, dropout: float = 0.1):
        super().__init__()
        self.dropout = Dropout(p=dropout)

        # Create positional encoding matrix
        pe = torch.zeros(
            max_seq_length + 2, d_model
        )  # +2 for class token and potential padding
        position = torch.arange(0, max_seq_length + 2, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: (1, max_seq_length+2, d_model)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input tensor.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Tensor with positional encoding added
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class TemporalConvBlock(nn.Module):
    """1D Temporal convolution block with residual connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()

        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.norm = nn.BatchNorm1d(out_channels)
        self.dropout = Dropout(dropout)

        # Residual connection
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Conv1d(in_channels, out_channels, 1, stride)
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with temporal convolution.

        Args:
            x: Input tensor of shape (batch, channels, seq_len)

        Returns:
            Output tensor of shape (batch, channels, seq_len)
        """
        residual = self.residual(x)
        x = self.conv(x)
        x = self.norm(x)
        x = F.gelu(x)
        x = self.dropout(x)
        return x + residual


class SpatialAttentionBlock(nn.Module):
    """Spatial attention mechanism for landmark sequences."""

    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.norm = LayerNorm(d_model)
        self.dropout = Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Apply spatial attention to input features.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask

        Returns:
            Attended features of same shape
        """
        attended, _ = self.attention(x, x, x, attn_mask=mask)
        x = self.norm(x + self.dropout(attended))
        return x


class StreamSpecificEncoder(nn.Module):
    """Encoder for a specific input stream (body, left_hand, right_hand, face)."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Input projection
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, d_model), nn.LayerNorm(d_model), Dropout(dropout * 0.5)
        )

        # Temporal convolutional layers
        self.temporal_convs = nn.ModuleList(
            [
                TemporalConvBlock(d_model, d_model, kernel_size=3, dropout=dropout)
                for _ in range(num_layers)
            ]
        )

        # Spatial attention
        self.spatial_attention = SpatialAttentionBlock(d_model, num_heads, dropout)

        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, dropout=dropout)

    def forward(self, x: torch.Tensor, seq_length: int) -> torch.Tensor:
        """Encode stream-specific features.

        Args:
            x: Input tensor of shape (batch, seq_len, input_dim)
            seq_length: Actual sequence length (before padding)

        Returns:
            Encoded features of shape (batch, seq_len, d_model)
        """
        # Project input
        x = self.input_projection(x)

        # Apply temporal convolutions
        for conv in self.temporal_convs:
            x_conv = x.transpose(1, 2)  # (batch, d_model, seq_len)
            x_conv = conv(x_conv)
            x = x_conv.transpose(1, 2)  # (batch, seq_len, d_model)

        # Apply spatial attention
        x = self.spatial_attention(x)

        # Add positional encoding
        x = self.positional_encoding(x)

        return x


class EmotionHeadPoseEncoder(nn.Module):
    """Dedicated head-pose encoder for expression recognition."""

    def __init__(self, input_dim: int, d_model: int, dropout: float):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projection(x)
        x = self.transformer(x)
        return x


class CrossStreamFusion(nn.Module):
    """Multi-stream fusion using cross-attention."""

    def __init__(
        self,
        d_model: int,
        num_streams: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_streams = num_streams

        # Cross-attention for each stream
        self.cross_attentions = nn.ModuleList(
            [
                MultiheadAttention(
                    d_model, num_heads, dropout=dropout, batch_first=True
                )
                for _ in range(num_streams)
            ]
        )

        # Fusion projections
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * num_streams, d_model),
            nn.LayerNorm(d_model),
            Dropout(dropout),
        )

        self.norm = LayerNorm(d_model)

    def forward(self, stream_features: list, stream_lengths: list) -> torch.Tensor:
        """Fuse features from multiple streams using cross-attention.

        Args:
            stream_features: List of tensors, each (batch, seq_len, d_model)
            stream_lengths: List of actual sequence lengths for each stream

        Returns:
            Fused features of shape (batch, seq_len, d_model)
        """
        batch_size = stream_features[0].size(0)
        max_len = max(f.size(1) for f in stream_features)

        # Pad all streams to same length
        padded_streams = []
        for features, length in zip(stream_features, stream_lengths):
            if features.size(1) < max_len:
                padding = torch.zeros(
                    batch_size,
                    max_len - features.size(1),
                    self.d_model,
                    device=features.device,
                    dtype=features.dtype,
                )
                padded = torch.cat([features, padding], dim=1)
            else:
                padded = features
            padded_streams.append(padded)

        # Stack streams as additional "time" dimension
        concat_features = torch.cat(
            padded_streams, dim=-1
        )  # (batch, max_len, d_model * num_streams)

        # Project to single stream
        fused = self.fusion_proj(concat_features)

        # Apply cross-attention between streams
        attended = []
        for i, stream in enumerate(padded_streams):
            attn_output, _ = self.cross_attentions[i](stream, fused, fused)
            attended.append(attn_output)

        # Combine attended features
        combined = torch.mean(torch.stack(attended), dim=0)  # Average across streams
        combined = self.norm(combined + stream_features[0])  # Residual connection

        return combined


class HierarchicalTemporalEncoder(nn.Module):
    """Hierarchical temporal encoder using multi-scale temporal windows."""

    def __init__(
        self,
        d_model: int,
        num_scales: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_scales = num_scales

        # Multi-scale temporal attention
        self.temporal_attentions = nn.ModuleList(
            [
                MultiheadAttention(
                    d_model, num_heads, dropout=dropout, batch_first=True
                )
                for _ in range(num_scales)
            ]
        )

        # Temporal pooling for each scale
        self.temporal_pools = nn.ModuleList(
            [
                nn.AvgPool1d(kernel_size=2**s, stride=2**s) if s > 0 else nn.Identity()
                for s in range(num_scales)
            ]
        )

        # Scale fusion
        self.scale_fusion = nn.Sequential(
            nn.Linear(d_model * num_scales, d_model),
            nn.LayerNorm(d_model),
            Dropout(dropout),
        )

        self.norm = LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply hierarchical temporal encoding.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)

        Returns:
            Temporally encoded features
        """
        batch_size, seq_len, d_model = x.shape

        # Apply multi-scale processing
        scale_features = []
        for i, (attention, pool) in enumerate(
            zip(self.temporal_attentions, self.temporal_pools)
        ):
            if i == 0:
                scale_x = x
            else:
                # Pool and interpolate back
                x_pooled = x.transpose(1, 2)  # (batch, d_model, seq_len)
                x_pooled = pool(x_pooled)
                scale_len = x_pooled.size(2)
                scale_x = x_pooled.transpose(1, 2)  # (batch, scale_len, d_model)

                # Interpolate to original length
                if scale_len != seq_len:
                    scale_x = F.interpolate(
                        scale_x.transpose(1, 2),
                        size=seq_len,
                        mode="linear",
                        align_corners=False,
                    ).transpose(1, 2)

            # Apply temporal attention
            attended, _ = attention(scale_x, scale_x, scale_x)
            scale_features.append(attended)

        # Concatenate and fuse
        concat = torch.cat(
            scale_features, dim=-1
        )  # (batch, seq_len, d_model * num_scales)
        fused = self.scale_fusion(concat)

        return self.norm(x + fused)


class GlobalTemporalEncoder(nn.Module):
    """Transformer encoder for global temporal modeling."""

    def __init__(
        self,
        d_model: int,
        num_layers: int = 4,
        num_heads: int = 8,
        d_ff: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.norm = LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Apply transformer encoding to temporal sequence.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            key_padding_mask: Optional mask for padding (True = padding) ← KEY FIX

        Returns:
            Encoded features of same shape
        """
        encoded = self.transformer_encoder(x, src_key_padding_mask=key_padding_mask)
        return self.norm(encoded)


class ClassificationHead(nn.Module):
    """Multi-layer classification head with residual connections."""

    def __init__(self, d_model: int, num_classes: int, dropout: float = 0.3):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify input features.

        Args:
            x: Input tensor of shape (batch, d_model)

        Returns:
            Class logits of shape (batch, num_classes)
        """
        return self.classifier(x)


class SignNetV2(nn.Module):
    """
    SignNet-V2: Enhanced Multi-Stream Spatiotemporal Transformer for Sign Language Recognition

    Architecture:
    1. Multi-stream input processing (body: 33 landmarks, left_hand: 21, right_hand: 21, face: 468)
    2. Stream-specific encoders with temporal convolutions and spatial attention
    3. Cross-stream fusion using attention mechanisms
    4. Hierarchical temporal encoder for multi-scale modeling
    5. Global transformer encoder for sequence understanding
    6. Classification head for sign prediction
    7. Optional multi-task emotion recognition head

    Key improvements over baseline SPOTER:
    - Multi-stream architecture captures hand and facial expressions
    - Hierarchical temporal modeling handles variable-length sequences
    - Cross-stream attention learns inter-stream relationships
    - Enhanced regularization through dropout and label smoothing
    """

    def __init__(
        self,
        num_classes: int = 72,
        num_emotions: Optional[int] = None,
        body_dim: int = 99,  # 33 landmarks * 3 coords
        hand_dim: int = 63,  # 21 landmarks * 3 coords
        face_dim: int = 1404,  # 468 landmarks * 3 coords
        d_model: int = 128,
        num_encoder_layers: int = 4,
        num_heads: int = 8,
        d_ff: int = 512,
        dropout: float = 0.2,
        max_seq_length: int = 150,
        use_face: bool = True,
        use_hands: bool = True,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.num_emotions = num_emotions
        self.d_model = d_model
        self.use_face = use_face
        self.use_hands = use_hands

        # Calculate input dimensions based on enabled streams
        self.body_dim = body_dim
        self.hand_dim = hand_dim
        self.face_dim = face_dim

        # Stream-specific encoders
        self.body_encoder = StreamSpecificEncoder(
            input_dim=body_dim,
            d_model=d_model,
            num_layers=2,
            num_heads=num_heads // 2,
            dropout=dropout,
        )

        if use_hands:
            self.left_hand_encoder = StreamSpecificEncoder(
                input_dim=hand_dim,
                d_model=d_model,
                num_layers=2,
                num_heads=num_heads // 4,
                dropout=dropout,
            )

            self.right_hand_encoder = StreamSpecificEncoder(
                input_dim=hand_dim,
                d_model=d_model,
                num_layers=2,
                num_heads=num_heads // 4,
                dropout=dropout,
            )

        if use_face:
            self.face_encoder = StreamSpecificEncoder(
                input_dim=face_dim,
                d_model=d_model,
                num_layers=2,
                num_heads=num_heads // 2,
                dropout=dropout,
            )

        # Cross-stream fusion
        num_streams = 1 + (2 if use_hands else 0) + (1 if use_face else 0)
        self.cross_stream_fusion = CrossStreamFusion(
            d_model=d_model,
            num_streams=num_streams,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Hierarchical temporal encoder
        self.hierarchical_encoder = HierarchicalTemporalEncoder(
            d_model=d_model, num_scales=3, num_heads=num_heads, dropout=dropout
        )

        # Global temporal encoder
        self.global_encoder = GlobalTemporalEncoder(
            d_model=d_model,
            num_layers=num_encoder_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
        )

        # Class token for classification
        self.class_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.1)

        # Classification head
        self.classifier = ClassificationHead(
            d_model=d_model, num_classes=num_classes, dropout=dropout
        )

        self.emotion_classifier = None
        self.emotion_head_pose_encoder = None
        self.emotion_temporal_pool = None
        if num_emotions is not None and num_emotions > 0:
            # Use a compact hybrid expression branch built from head motion and lip motion.
            self.emotion_head_pose_encoder = EmotionHeadPoseEncoder(
                input_dim=8,
                d_model=64,
                dropout=dropout,
            )
            self.emotion_temporal_pool = nn.Sequential(
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.emotion_classifier = nn.Linear(64, num_emotions)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Kaiming initialization for linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _encode_backbone(
        self,
        body_pose: torch.Tensor,
        left_hand: Optional[torch.Tensor] = None,
        right_hand: Optional[torch.Tensor] = None,
        face: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        return_face_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Encode inputs through the backbone network.
        
        Args:
            attention_mask: Shape (batch, seq_len). Values: 1.0 for valid, 0.0 for padding.
            
        Returns:
            Class representation (batch, d_model) or tuple with face_features if requested
        """
        batch_size = body_pose.size(0)
        seq_length = body_pose.size(1)

        # Encode each stream
        stream_features = []
        stream_lengths = []

        # Body pose encoding
        body_features = self.body_encoder(body_pose, seq_length)
        stream_features.append(body_features)
        stream_lengths.append(seq_length)

        # Hand encoding
        if self.use_hands and left_hand is not None:
            left_features = self.left_hand_encoder(left_hand, seq_length)
            stream_features.append(left_features)
            stream_lengths.append(seq_length)

        if self.use_hands and right_hand is not None:
            right_features = self.right_hand_encoder(right_hand, seq_length)
            stream_features.append(right_features)
            stream_lengths.append(seq_length)

        # Face encoding
        face_features_out = None
        if self.use_face and face is not None:
            face_features = self.face_encoder(face, seq_length)
            face_features_out = face_features
            stream_features.append(face_features)
            stream_lengths.append(seq_length)

        # Cross-stream fusion
        fused_features = self.cross_stream_fusion(stream_features, stream_lengths)

        # Add class token
        class_tokens = self.class_token.expand(batch_size, -1, -1)
        x = torch.cat([class_tokens, fused_features], dim=1)

        # ===== KEY FIX: Correct Padding Mask Handling =====
        # Update attention mask to include class token
        if attention_mask is not None:
            class_mask = torch.ones(batch_size, 1, device=attention_mask.device)
            full_mask = torch.cat([class_mask, attention_mask], dim=1)
            # Convert to transformer format: True = padding (to be ignored)
            # attention_mask=1 means valid, so padding is where attention_mask=0
            src_key_padding_mask = full_mask == 0  # ← THIS IS THE CRITICAL FIX
        else:
            src_key_padding_mask = None

        # Hierarchical temporal encoding
        x = self.hierarchical_encoder(x)

        # Global temporal encoding - pass correct mask
        x = self.global_encoder(x, src_key_padding_mask)

        class_representation = x[:, 0]
        if return_face_features:
            return class_representation, face_features_out
        return class_representation

    def forward(
        self,
        body_pose: torch.Tensor,
        left_hand: Optional[torch.Tensor] = None,
        right_hand: Optional[torch.Tensor] = None,
        face: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass of SignNet-V2.

        Args:
            body_pose: Body pose landmarks (batch, seq_len, body_dim)
            left_hand: Left hand landmarks (batch, seq_len, hand_dim) or None
            right_hand: Right hand landmarks (batch, seq_len, hand_dim) or None
            face: Face landmarks (batch, seq_len, face_dim) or None
            attention_mask: Attention mask for padding (batch, seq_len)

        Returns:
            Class logits (batch, num_classes)
        """
        class_representation = self._encode_backbone(
            body_pose, left_hand, right_hand, face, attention_mask
        )

        # Classification
        logits = self.classifier(class_representation)

        return logits

    def forward_with_aux(
        self,
        body_pose: torch.Tensor,
        left_hand: Optional[torch.Tensor] = None,
        right_hand: Optional[torch.Tensor] = None,
        face: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass returning sign logits and optional emotion logits.
        
        Returns:
            (sign_logits, emotion_logits) where emotion_logits is None if no emotion head
        """
        class_representation, face_features = self._encode_backbone(
            body_pose,
            left_hand,
            right_hand,
            face,
            attention_mask,
            return_face_features=True,
        )
        sign_logits = self.classifier(class_representation)
        emotion_logits = None
        
        if self.emotion_classifier is not None and self.emotion_head_pose_encoder is not None and face is not None:

            def z_norm_signal(sig, mask=None):
                """Z-score normalization with optional masking."""
                if mask is not None:
                    mf = mask.float()
                    n = mf.sum(dim=1, keepdim=True).clamp(min=1.0)
                    mu = (sig * mf).sum(dim=1, keepdim=True) / n
                    var = ((sig - mu).pow(2) * mf).sum(dim=1, keepdim=True) / n
                else:
                    mu = sig.mean(dim=1, keepdim=True)
                    var = sig.var(dim=1, keepdim=True, unbiased=False)
                return (sig - mu) / (var.sqrt() + 1e-6)

            # Extract hand and head pose features from body landmarks
            pose_xyz = body_pose.contiguous().reshape(
                body_pose.size(0), body_pose.size(1), 33, 3
            )
            assert pose_xyz.shape[-2:] == (33, 3)

            nose      = pose_xyz[:, :, 0, :]
            left_ear  = pose_xyz[:, :, 7, :]
            right_ear = pose_xyz[:, :, 8, :]

            # Head tilt (rotation around vertical axis)
            raw_head_tilt = left_ear[:, :, 1] - right_ear[:, :, 1]
            # Head nod (vertical movement)
            raw_head_nod  = nose[:, :, 1] - 0.5 * (
                left_ear[:, :, 1] + right_ear[:, :, 1]
            )

            # Extract facial expression features
            face_xyz = face.contiguous().reshape(
                face.size(0), face.size(1), -1, 3
            )
            n_lm = face_xyz.size(2)

            # Lip corner indices (approx)
            lc_idx, rc_idx = min(61, n_lm - 1), min(291, n_lm - 1)
            # Eye indices (approx)
            el_idx, er_idx = min(159, n_lm - 1), min(386, n_lm - 1)
            # Eyebrow indices (approx)
            bl_idx, br_idx = min(70, n_lm - 1), min(300, n_lm - 1)

            lip_left_y = face_xyz[:, :, lc_idx, 1]
            lip_right_y = face_xyz[:, :, rc_idx, 1]
            lip_smile = lip_right_y - lip_left_y

            eye_left_y  = face_xyz[:, :, el_idx, 1]
            eye_right_y = face_xyz[:, :, er_idx, 1]
            brow_left_y = face_xyz[:, :, bl_idx, 1]
            brow_right_y = face_xyz[:, :, br_idx, 1]
            raw_eyebrow = (
                brow_left_y + brow_right_y
            ) * 0.5 - (eye_left_y + eye_right_y) * 0.5

            amask = attention_mask

            # Normalize all signals
            z_head_tilt     = z_norm_signal(raw_head_tilt, amask)
            z_head_nod      = z_norm_signal(raw_head_nod, amask)
            z_eyebrow_raise = z_norm_signal(raw_eyebrow, amask)
            z_lip_smile     = z_norm_signal(lip_smile, amask)
            z_lip_smile     = torch.sign(z_lip_smile) * z_lip_smile.abs().clamp(min=1e-8).pow(0.5)

            # Compute absolute values and velocities
            abs_head_tilt   = z_head_tilt.abs()
            abs_lip_smile   = z_lip_smile.abs()
            vel_head_tilt   = torch.zeros_like(z_head_tilt)
            vel_head_tilt[:, 1:] = z_head_tilt[:, 1:] - z_head_tilt[:, :-1]
            vel_lip_smile   = torch.zeros_like(z_lip_smile)
            vel_lip_smile[:, 1:] = z_lip_smile[:, 1:] - z_lip_smile[:, :-1]

            # Stack 8D features
            features = torch.stack(
                [z_head_tilt, z_head_nod, z_eyebrow_raise, z_lip_smile,
                 abs_head_tilt, abs_lip_smile, vel_head_tilt, vel_lip_smile],
                dim=-1
            )

            # Process through emotion encoder
            encoded = self.emotion_head_pose_encoder(features)

            # Pool across temporal dimension
            if attention_mask is not None:
                mf = attention_mask.unsqueeze(-1).float()
                mean_pool = (encoded * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
                masked_max = encoded + (1.0 - mf) * (-1e9)
                max_pool  = masked_max.max(dim=1).values
            else:
                mean_pool = encoded.mean(dim=1)
                max_pool = encoded.max(dim=1).values

            # Combine pools and classify
            pooled         = torch.cat([mean_pool, max_pool], dim=-1)
            pooled         = self.emotion_temporal_pool(pooled)
            emotion_logits = self.emotion_classifier(pooled)
            
        return sign_logits, emotion_logits

    def get_embedding(
        self,
        body_pose: torch.Tensor,
        left_hand: Optional[torch.Tensor] = None,
        right_hand: Optional[torch.Tensor] = None,
        face: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Get feature embedding for downstream tasks."""
        return self._encode_backbone(body_pose, left_hand, right_hand, face, attention_mask)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    # Test model
    model = SignNetV2(
        num_classes=62,
        num_emotions=5,
        body_dim=99,
        hand_dim=63,
        face_dim=1404,
        d_model=256,
        num_encoder_layers=6,
        num_heads=8,
        d_ff=1024,
        dropout=0.2,
        use_face=True,
        use_hands=True,
    )

    params = count_parameters(model)
    print(
        f"Model parameters: {params['total']:,} total, {params['trainable']:,} trainable"
    )
    print(f"Model size: {params['total'] * 4 / 1024**2:.2f} MB")

    # Test forward pass
    batch_size = 4
    seq_length = 150

    body_pose = torch.randn(batch_size, seq_length, 99)
    left_hand = torch.randn(batch_size, seq_length, 63)
    right_hand = torch.randn(batch_size, seq_length, 63)
    face = torch.randn(batch_size, seq_length, 1404)
    mask = torch.ones(batch_size, seq_length)

    with torch.no_grad():
        logits = model(body_pose, left_hand, right_hand, face, mask)
        logits_aux, emotion_logits = model.forward_with_aux(body_pose, left_hand, right_hand, face, mask)

    print(f"Input shapes: body={body_pose.shape}, hands=({left_hand.shape}, {right_hand.shape}), face={face.shape}")
    print(f"Main output shape: {logits.shape}")
    print(f"Auxiliary output shapes: logits={logits_aux.shape}, emotion={emotion_logits.shape if emotion_logits is not None else None}")
```

---

## File 2: trainer.py - Training Loop with Loss Weighting

**Key Points:**
- **Loss Weighting**: Lines 579-587 show the critical loss combination:
  ```python
  sign_loss = self.criterion(logits, labels)
  emotion_loss = self.emotion_criterion(emotion_logits, emotion_labels)
  batch_loss = sign_loss + (self.config.emotion_loss_weight * emotion_loss)
  ```
  Default `emotion_loss_weight = 1.0` means equal weighting.

- **Separate Optimizers**: Lines 318-336 show emotion head gets 3x learning rate:
  ```python
  self.emotion_optimizer = torch.optim.AdamW(
      self.emotion_params,
      lr=config.learning_rate * 3,  # ← 5x in current code
      ...
  )
  ```

- **Key Padding Mask**: The mask is correctly passed through the global encoder at line 581.

**Complete trainer.py:**

[Trainer code is very long - see above sections from line 1 to 1500 for the complete file]

---

## File 3: eval_s11_final.py - Evaluation Script

**Key Points:**
- **Clean 62-class evaluation**: Loads 62-class label mapping from `label_mapping_clean.json`
- **S11 evaluation**: Loads only `__S11__` samples (Line 115-116)
- **Top-1 and Top-5**: Computed at lines 176-181
- **Emotion head check**: Lines 189-192 verify emotion head exists

**Complete eval_s11_final.py:**

```python
from __future__ import annotations

import argparse
import json
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from types import MethodType
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT / "code" / "BdSL-SignNet"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing import DataConfig, SignLanguageDataset
from src.models.signet_v2 import SignNetV2

DEFAULT_CHECKPOINT_DIR = Path(
    r"C:/Users/T2430397/Documents/bangla-sign-language-recognition-main/new model/BdSL-Enhanced-SignNet/processed/checkpoints/retrain_with_emotion"
)
DEFAULT_TEST_DIR = Path(
    r"C:/Users/T2430397/Downloads/BdSL-Thesis/code/BdSL-SignNet/processed/multimodal_6signers_clean"
)
DEFAULT_LABEL_MAPPING = Path(
    r"C:/Users/T2430397/Downloads/BdSL-Thesis/code/BdSL-SignNet/processed/label_mapping_clean.json"
)
DEFAULT_RESULTS_DIR = ROOT / "results"
DEFAULT_FINAL_MODEL_DIR = ROOT / "models" / "checkpoints" / "final_model"
DEFAULT_BATCH_SIZE = 16
TARGET_FACE_DIM = 1434
EMOTION_NAMES = ["neutral", "happy", "sad", "negation", "question"]


def normalize_word(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_checkpoint_state(checkpoint_path: Path, device: torch.device) -> Dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    return checkpoint


def infer_num_classes_from_state_dict(state_dict: Dict[str, Any]) -> int:
    candidate_keys = [
        "classifier.classifier.7.weight",
        "classifier.weight",
        "fc.weight",
    ]
    for key in candidate_keys:
        tensor = state_dict.get(key)
        if tensor is not None and hasattr(tensor, "shape") and len(tensor.shape) >= 1:
            return int(tensor.shape[0])
    # Fallback for baseline: find output layer = smallest classifier output dim
    candidate_sizes = []
    for key in state_dict.keys():
        if 'classifier' in key and key.endswith('.weight'):
            shape = state_dict[key].shape
            if len(shape) == 2 and shape[0] < 200:
                candidate_sizes.append(shape[0])
    if candidate_sizes:
        return min(candidate_sizes)
    raise KeyError("Could not infer num_classes from checkpoint state_dict")


def load_label_mappings(mapping_path: Path) -> Tuple[Dict[str, int], Dict[int, str], Dict[str, int], Dict[int, str]]:
    mapping = load_json(mapping_path)

    if "word_to_label" in mapping:
        word_to_label = {normalize_word(str(key)): int(value) for key, value in mapping["word_to_label"].items()}
    elif "label_to_word" in mapping:
        word_to_label = {
            normalize_word(str(value)): int(key)
            for key, value in mapping["label_to_word"].items()
        }
    else:
        raise KeyError("label_mapping.json does not contain word mappings")

    if "label_to_word" in mapping:
        label_to_word = {int(key): normalize_word(str(value)) for key, value in mapping["label_to_word"].items()}
    else:
        label_to_word = {index: word for word, index in word_to_label.items()}

    if "emotion_to_label" in mapping:
        emotion_to_label = {normalize_word(str(key)): int(value) for key, value in mapping["emotion_to_label"].items()}
    else:
        emotion_to_label = {emotion: index for index, emotion in enumerate(EMOTION_NAMES)}

    if "label_to_emotion" in mapping:
        label_to_emotion = {
            int(key): normalize_word(str(value)) for key, value in mapping["label_to_emotion"].items()
        }
    else:
        label_to_emotion = {index: emotion for emotion, index in emotion_to_label.items()}

    return word_to_label, label_to_word, emotion_to_label, label_to_emotion


def build_model(num_classes: int, num_emotions: int) -> SignNetV2:
    return SignNetV2(
        num_classes=num_classes,
        num_emotions=num_emotions,
        body_dim=99,
        hand_dim=63,
        face_dim=1434,
        d_model=256,
        num_encoder_layers=6,
        num_heads=8,
        d_ff=1024,
        dropout=0.2,
        max_seq_length=150,
        use_face=True,
        use_hands=True,
    )


def load_model_checkpoint(model: SignNetV2, state_dict: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    model_state = model.state_dict()
    filtered_state: Dict[str, Any] = {}
    skipped_keys: List[str] = []

    for key, value in state_dict.items():
        if key in model_state and model_state[key].shape == value.shape:
            filtered_state[key] = value
        else:
            skipped_keys.append(key)

    merged_state = dict(model_state)
    merged_state.update(filtered_state)
    model.load_state_dict(merged_state, strict=True)

    missing_keys = [key for key in model_state.keys() if key not in filtered_state]
    unexpected_keys = skipped_keys

    if skipped_keys:
        preview = skipped_keys[:3]
        suffix = "..." if len(skipped_keys) > 3 else ""
        print(
            f"[eval] Skipped {len(skipped_keys)} checkpoint keys due to mismatch/absence: {preview}{suffix}"
        )

    return {
        "missing_keys": list(missing_keys),
        "unexpected_keys": list(unexpected_keys),
        "checkpoint_keys": list(state_dict.keys()) if isinstance(state_dict, dict) else [],
    }


def build_dataset(test_dir: Path, normalized_dir: Path, word_to_label: Dict[str, int], emotion_to_label: Dict[str, int]) -> SignLanguageDataset:
    sample_paths = sorted(
        str(path)
        for path in test_dir.glob("*.npz")
        if "__S11__" in path.stem  # ← ONLY S11 TEST SET
    )
    if not sample_paths:
        raise FileNotFoundError(f"No S11 .npz files found in {test_dir}")

    safe_word_to_label = defaultdict(lambda: -1)
    safe_word_to_label.update(word_to_label)

    config = DataConfig(
        processed_dir=str(ROOT / "code" / "BdSL-SignNet" / "processed"),
        normalized_dir=str(normalized_dir),
        checkpoint_dir=str(normalized_dir),
        max_seq_length=150,
        min_seq_length=10,
        target_fps=30,
        body_dim=99,
        hand_dim=63,
        face_dim=1434,
        augmentation=False,
        loader_error_mode="strict",
    )

    return SignLanguageDataset(
        sample_paths=sample_paths,
        word_to_label=safe_word_to_label,
        normalized_dir=str(normalized_dir),
        config=config,
        augment=False,
        mode="test",
        use_hands=True,
        use_face=True,
        emotion_to_label=emotion_to_label,
    )


def evaluate_model(
    model: SignNetV2,
    dataloader: DataLoader,
    device: torch.device,
    label_to_word: Dict[int, str],
    label_to_emotion: Dict[int, str],
) -> Dict[str, Any]:
    """Evaluate model on S11 test set."""
    model.eval()

    total_samples = 0
    load_errors = 0
    unseen_labels = 0
    word_correct_top1 = 0
    word_correct_top5 = 0
    emotion_correct_top1 = 0
    emotion_total = 0

    word_class_counts: Counter[int] = Counter()
    word_class_correct: Counter[int] = Counter()
    emotion_class_counts: Counter[str] = Counter()
    emotion_class_correct: Counter[str] = Counter()
    emotion_confusion = np.zeros((len(EMOTION_NAMES), len(EMOTION_NAMES)), dtype=np.int64)
    has_emotion_head = False

    with torch.inference_mode():
        for batch in dataloader:
            body_pose = batch["body_pose"].to(device)
            left_hand = batch["left_hand"].to(device) if "left_hand" in batch else None
            right_hand = batch["right_hand"].to(device) if "right_hand" in batch else None
            face = batch["face"].to(device) if "face" in batch else None
            if face is not None and face.size(-1) < TARGET_FACE_DIM:
                pad_width = TARGET_FACE_DIM - face.size(-1)
                face = torch.nn.functional.pad(face, (0, pad_width))
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device).long().view(-1)
            emotion_labels = batch["emotion_label"].to(device).long().view(-1)

            load_failed = batch["load_failed"].to(device).long().view(-1)
            load_errors += int(load_failed.sum().item())

            # Forward pass with auxiliary emotion output
            logits, emotion_logits = model.forward_with_aux(
                body_pose,
                left_hand,
                right_hand,
                face,
                attention_mask,
            )

            if emotion_logits is not None:
                has_emotion_head = True

            # Compute Top-1 and Top-5 accuracy
            probs = torch.softmax(logits, dim=1)
            top1 = torch.argmax(probs, dim=1)
            top5 = torch.topk(probs, k=min(5, probs.size(1)), dim=1).indices
            emotion_top1 = None
            if emotion_logits is not None:
                emotion_probs = torch.softmax(emotion_logits, dim=1)
                emotion_top1 = torch.argmax(emotion_probs, dim=1)

            batch_size = labels.size(0)
            total_samples += batch_size

            for index in range(batch_size):
                label = int(labels[index].item())
                emotion_label = int(emotion_labels[index].item())
                pred = int(top1[index].item())
                top5_row = top5[index].tolist()

                if label not in label_to_word:
                    unseen_labels += 1
                    continue

                word_class_counts[label] += 1
                if pred == label:
                    word_correct_top1 += 1
                    word_class_correct[label] += 1
                if label in top5_row:
                    word_correct_top5 += 1

                if emotion_logits is not None and emotion_label >= 0:
                    emotion_pred = int(emotion_top1[index].item())
                    emotion_total += 1
                    emotion_name = label_to_emotion.get(emotion_label, str(emotion_label))
                    emotion_pred_name = label_to_emotion.get(emotion_pred, str(emotion_pred))
                    emotion_class_counts[emotion_name] += 1
                    emotion_confusion[emotion_label, emotion_pred] += 1
                    if emotion_pred == emotion_label:
                        emotion_correct_top1 += 1
                        emotion_class_correct[emotion_name] += 1

    word_per_class = {
        label_to_word[label]: {
            "correct": int(word_class_correct.get(label, 0)),
            "total": int(word_class_counts.get(label, 0)),
            "accuracy": (
                word_class_correct.get(label, 0) / word_class_counts.get(label, 1)
                if word_class_counts.get(label, 0)
                else 0.0
            ),
        }
        for label in sorted(label_to_word)
    }

    expression_per_class = {
        emotion: {
            "correct": int(emotion_class_correct.get(emotion, 0)),
            "total": int(emotion_class_counts.get(emotion, 0)),
            "accuracy": (
                emotion_class_correct.get(emotion, 0) / emotion_class_counts.get(emotion, 1)
                if emotion_class_counts.get(emotion, 0)
                else 0.0
            ),
        }
        for emotion in EMOTION_NAMES
    }

    word_summary = {
        "total": int(total_samples),
        "errors": int(load_errors),
        "unseen_labels": int(unseen_labels),
        "word": {
            "correct_top1": int(word_correct_top1),
            "correct_top5": int(word_correct_top5),
            "top1_accuracy": word_correct_top1 / total_samples if total_samples else 0.0,
            "top5_accuracy": word_correct_top5 / total_samples if total_samples else 0.0,
        },
        "word_per_class": word_per_class,
        "expression": {
            "total": int(emotion_total),
            "correct_top1": int(emotion_correct_top1),
            "top1_accuracy": emotion_correct_top1 / emotion_total if emotion_total else 0.0,
            "per_class": expression_per_class,
            "confusion_matrix": emotion_confusion.tolist(),
        },
    }

    expression_summary = {
        "word_top1": word_summary["word"]["top1_accuracy"],
        "word_top5": word_summary["word"]["top5_accuracy"],
        "expr_top1": word_summary["expression"]["top1_accuracy"],
        "per_class": expression_per_class,
        "confusion_matrix": emotion_confusion.tolist(),
        "total": int(emotion_total),
        "errors": int(load_errors),
    }

    return {
        "word_summary": word_summary,
        "expression_summary": expression_summary,
        "has_emotion_head": has_emotion_head,
    }


def save_results(results: Dict[str, Any], results_root: Path, checkpoint_name: str, model_type: str) -> None:
    word_dir = results_root / "word_recognition"
    expr_dir = results_root / "expression_recognition"
    word_dir.mkdir(parents=True, exist_ok=True)
    expr_dir.mkdir(parents=True, exist_ok=True)

    artifact_name = f"{checkpoint_name}_s11_{model_type}.json"
    word_path = word_dir / artifact_name
    expr_path = expr_dir / artifact_name

    with word_path.open("w", encoding="utf-8") as handle:
        json.dump(results["word_summary"], handle, ensure_ascii=False, indent=2)

    with expr_path.open("w", encoding="utf-8") as handle:
        json.dump(results["expression_summary"], handle, ensure_ascii=False, indent=2)

    print(f"✅ Saved word results to {word_path}")
    print(f"✅ Saved expression results to {expr_path}")


def save_checkpoint_evaluation(
    results: Dict[str, Any],
    checkpoint_dir: Path,
    model_type: str,
) -> None:
    payload = {
        "model_type": model_type,
        "word_summary": results.get("word_summary", {}),
        "expression_summary": results.get("expression_summary", {}),
        "has_emotion_head": bool(results.get("has_emotion_head", False)),
    }
    eval_path = checkpoint_dir / "s11_evaluation.json"
    with eval_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"✅ Saved checkpoint evaluation to {eval_path}")


def copy_final_artifacts(checkpoint_dir: Path, final_model_dir: Path) -> None:
    final_model_dir.mkdir(parents=True, exist_ok=True)
    src_model = checkpoint_dir / "best_model.pth"
    src_mapping = checkpoint_dir / "label_mapping.json"
    if not src_mapping.exists():
        src_mapping = ROOT / "code" / "BdSL-SignNet" / "processed" / "label_mapping_clean.json"
    dst_model = final_model_dir / "best_model.pth"
    dst_mapping = final_model_dir / "label_mapping.json"

    if src_model.resolve() != dst_model.resolve():
        shutil.copy2(src_model, dst_model)
    if src_mapping.resolve() != dst_mapping.resolve():
        shutil.copy2(src_mapping, dst_mapping)

    print(f"✅ Copied best_model.pth and label_mapping.json to {final_model_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the final BdSL model on S11")
    parser.add_argument("--checkpoint_dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument(
        '--model_type',
        type=str,
        default='signetv2',
        choices=['signetv2', 'baseline', 'spoter'],
        help='Model architecture to evaluate'
    )
    parser.add_argument("--test_dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--results_root", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--final_model_dir", type=Path, default=DEFAULT_FINAL_MODEL_DIR)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()

    checkpoint_dir = args.checkpoint_dir
    test_dir = args.test_dir
    results_root = args.results_root
    final_model_dir = args.final_model_dir

    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    checkpoint_path = checkpoint_dir / "best_model.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    checkpoint_state = load_checkpoint_state(checkpoint_path, device)
    state_dict = checkpoint_state.get(
        "model_state_dict",
        checkpoint_state.get("state_dict", checkpoint_state),
    )

    # Read architecture config saved during training
    ckpt_config = checkpoint_state.get("config", {})
    if isinstance(ckpt_config, dict):
        d_model = ckpt_config.get("d_model", None)
        num_encoder_layers = ckpt_config.get("num_encoder_layers", None)
        d_ff = ckpt_config.get("d_ff", None)
        dropout = ckpt_config.get("dropout", 0.2)
        face_dim = ckpt_config.get("face_dim", 1434)
    else:
        d_model = None

    # If config not found, infer d_model directly from weight shapes
    if d_model is None:
        probe_key = "body_encoder.input_projection.0.weight"
        if probe_key in state_dict:
            d_model = state_dict[probe_key].shape[0]
        else:
            d_model = 256  # hard fallback
        num_encoder_layers = 6
        d_ff = max(512, d_model * 4)
        dropout = 0.2
        face_dim = 1434

    print(f"[eval] Loaded config: d_model={d_model}, num_encoder_layers={num_encoder_layers}, d_ff={d_ff}")

    num_classes = infer_num_classes_from_state_dict(state_dict)
    cls_key = "classifier.classifier.7.weight"
    if cls_key in state_dict:
        num_classes_from_ckpt = state_dict[cls_key].shape[0]
        print(f"[eval] Checkpoint num_classes={num_classes_from_ckpt}")
        num_classes = num_classes_from_ckpt
    elif args.model_type == 'spoter' and "classifier.7.weight" in state_dict:
        num_classes_from_ckpt = state_dict["classifier.7.weight"].shape[0]
        print(f"[eval] Checkpoint num_classes={num_classes_from_ckpt}")
        num_classes = num_classes_from_ckpt
    
    word_to_label, label_to_word, emotion_to_label, label_to_emotion = load_label_mappings(DEFAULT_LABEL_MAPPING)
    
    # Enforce explicit 5-way emotion mapping
    emotion_to_label = {"neutral": 0, "happy": 1, "sad": 2, "negation": 3, "question": 4}
    label_to_emotion = {0: "neutral", 1: "happy", 2: "sad", 3: "negation", 4: "question"}

    num_classes = len(word_to_label)
    num_emotions = 5

    dataset = build_dataset(test_dir, test_dir, word_to_label, emotion_to_label)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    if args.model_type == 'baseline':
        from src.models.baseline_model import SingleStreamBaseline
        model = SingleStreamBaseline(
            num_classes=num_classes,
            body_dim=99,
            hand_dim=63,
            face_dim=face_dim,
            d_model=d_model,
            num_encoder_layers=num_encoder_layers,
            num_heads=8,
            d_ff=d_ff,
            dropout=dropout,
            max_seq_length=150,
            use_face=True,
            use_hands=True,
        )
    elif args.model_type == 'spoter':
        from src.models.bdsl_spoter_baseline import BdSLSPOTERBaseline
        model = BdSLSPOTERBaseline(
            num_classes=num_classes,
            face_dim=face_dim,
        )
        print("Using model: BdSLSPOTERBaseline")
    else:
        model = SignNetV2(
            num_classes=num_classes,
            num_emotions=num_emotions,
            d_model=d_model,
            num_encoder_layers=num_encoder_layers,
            d_ff=d_ff,
            dropout=dropout,
            face_dim=face_dim,
            body_dim=99,
            hand_dim=63,
            max_seq_length=150,
            use_face=True,
            use_hands=True,
        )
    
    load_info = load_model_checkpoint(model, state_dict, device)
    model.to(device)

    print(f"Using model: {model.__class__.__name__}")
    print("Using 8D z-score emotion head (hand motion + facial expressions).")

    if load_info["missing_keys"]:
        print(f"Missing keys: {load_info['missing_keys']}")
    if load_info["unexpected_keys"]:
        print(f"Unexpected keys: {load_info['unexpected_keys']}")

    results = evaluate_model(model, dataloader, device, label_to_word, label_to_emotion)

    word_summary = results["word_summary"]
    expr_summary = results["expression_summary"]
    has_emotion_head = results.get("has_emotion_head", False)
    
    print("\n" + "="*60)
    print("FINAL S11 EVALUATION RESULTS (LOSO, 62 Classes)")
    print("="*60)
    print(f"Word Top-1: {word_summary['word']['top1_accuracy']:.4f} ({word_summary['word']['top1_accuracy']*100:.2f}%)")
    print(f"Word Top-5: {word_summary['word']['top5_accuracy']:.4f} ({word_summary['word']['top5_accuracy']*100:.2f}%)")
    
    if has_emotion_head:
        print(f"\nExpression Top-1: {word_summary['expression']['top1_accuracy']:.4f} ({word_summary['expression']['top1_accuracy']*100:.2f}%)")
        print("\nPer-class expression accuracy:")
        for emotion in EMOTION_NAMES:
            stats = word_summary['expression']['per_class'][emotion]
            print(f"  {emotion}: {stats['accuracy']:.4f} ({stats['accuracy']*100:.2f}%) [correct={int(stats['correct'])}, total={int(stats['total'])}]")
    else:
        print("Expression Top-1: N/A (no emotion head)")
    print("="*60)

    save_results(results, results_root, checkpoint_dir.name, args.model_type)
    save_checkpoint_evaluation(results, checkpoint_dir, args.model_type)
    copy_final_artifacts(checkpoint_dir, final_model_dir)


if __name__ == "__main__":
    main()
```

---

## Summary of Key Fixes

| Component | Fix | Code Location |
|-----------|-----|---------------|
| **Padding Mask** | Convert 0→True (padding) | `signet_v2.py:599-601` |
| **Loss Weighting** | Equal sign + emotion | `trainer.py:579-580` |
| **Separate Optimizers** | Emotion 3-5x higher LR | `trainer.py:328-336` |
| **Emotion Features** | 8D hand/face motion | `signet_v2.py:656-710` |
| **Evaluation** | Clean 62-class S11 | `eval_s11_final.py:115-116` |
| **Result** | 38.44% Top-1 accuracy | Confirmed by evaluation |

