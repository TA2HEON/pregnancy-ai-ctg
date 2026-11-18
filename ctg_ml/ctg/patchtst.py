"""Hugging Face PatchTST classifier, randomly initialized (no pretrained weights)."""
import torch
from torch import nn


class ExportPatchify(nn.Module):
    """Equivalent fixed-window Gather avoids legacy ONNX negative-axis unfold bug."""
    def __init__(self):
        super().__init__()
        indices = torch.arange(119)[:, None] * 60 + torch.arange(120)[None, :]
        self.register_buffer('indices', indices.reshape(-1), persistent=False)

    def forward(self, values):
        selected = values.index_select(1, self.indices)
        return selected.reshape(values.shape[0], 119, 120, 4).permute(0, 3, 1, 2)


class CTGPatchTST(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        from transformers import PatchTSTConfig, PatchTSTForClassification
        config = PatchTSTConfig(
            num_input_channels=4, context_length=7200,
            patch_length=120, patch_stride=60,
            num_hidden_layers=2, d_model=64, num_attention_heads=4,
            ffn_dim=128, channel_attention=True, share_embedding=True,
            norm_type='layernorm', scaling=None, do_mask_input=False,
            attention_dropout=dropout, ff_dropout=dropout,
            head_dropout=dropout, pooling_type='mean', num_targets=3,
        )
        self.network = PatchTSTForClassification(config)

    def forward(self, x):
        # Keep the baseline's four channels, fixed scaling and missingness masks.
        # Library expects [batch, time, channels]. Mask channels are observed data.
        values = x.transpose(1, 2)
        observed = torch.cat((x[:, 2:4], torch.ones_like(x[:, 2:4])), 1).transpose(1, 2)
        return self.network(past_values=values, past_observed_mask=observed).prediction_logits
