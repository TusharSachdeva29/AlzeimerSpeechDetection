import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers import Wav2Vec2Model, BertModel
import enhanced_config as config

class CoAttentionModule(nn.Module):
    """Co-attention that supports different dims for query vs key/value."""
    def __init__(self, query_dim: int, kv_dim: int, out_dim: int | None = None):
        super().__init__()
        out_dim = out_dim or query_dim
        self.query_proj = nn.Linear(query_dim, out_dim)
        self.key_proj   = nn.Linear(kv_dim,   out_dim)
        self.value_proj = nn.Linear(kv_dim,   out_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, query_features, key_value_features):
        q = self.query_proj(query_features)            # (B, Sq, Dq)
        k = self.key_proj(key_value_features)          # (B, Skv, Dq)
        v = self.value_proj(key_value_features)        # (B, Skv, Dq)
        att = torch.bmm(q, k.transpose(1, 2))          # (B, Sq, Skv)
        w = self.softmax(att)
        out = torch.bmm(w, v)                          # (B, Sq, Dq)
        return out

def _unfreeze_last_n(model, encoder_attr: str, block_attr: str, n: int):
    if n <= 0:
        return
    try:
        encoder = getattr(model, encoder_attr)
        layers = getattr(encoder, block_attr)  # wav2vec2: encoder.layers; bert: encoder.layer
        for i, layer in enumerate(layers):
            requires = (i >= len(layers) - n)
            for p in layer.parameters():
                p.requires_grad = requires
    except Exception:
        pass

class EnhancedFFGModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.acoustic_model = Wav2Vec2Model.from_pretrained(config.ACOUSTIC_MODEL_NAME)
        self.linguistic_model = BertModel.from_pretrained(config.LINGUISTIC_MODEL_NAME)

        for p in self.acoustic_model.parameters():
            p.requires_grad = False
        for p in self.linguistic_model.parameters():
            p.requires_grad = False

        self.fine_tune_enabled = False

        self.prosodic_extractor = nn.Sequential(
            nn.Linear(config.PROSODIC_FEATURE_DIM, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(256, config.ACOUSTIC_DIM),
        )

        self.paralinguistic_extractor = nn.Sequential(
            nn.Linear(config.PARALINGUISTIC_FEATURE_DIM, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(256, config.LINGUISTIC_DIM),
        )

        self.acoustic_transformer = nn.TransformerEncoderLayer(
            d_model=config.ACOUSTIC_DIM, nhead=8, batch_first=True
        )
        self.linguistic_transformer = nn.TransformerEncoderLayer(
            d_model=config.LINGUISTIC_DIM, nhead=8, batch_first=True
        )

        # Text queries audio -> returns LINGUISTIC_DIM
        self.co_attention_acoustic = nn.ModuleList([
            CoAttentionModule(query_dim=config.LINGUISTIC_DIM, kv_dim=config.ACOUSTIC_DIM)
            for _ in range(config.NUM_ATTENTION_LAYERS)
        ])
        # Audio queries text -> returns ACOUSTIC_DIM
        self.co_attention_linguistic = nn.ModuleList([
            CoAttentionModule(query_dim=config.ACOUSTIC_DIM, kv_dim=config.LINGUISTIC_DIM)
            for _ in range(config.NUM_ATTENTION_LAYERS)
        ])

        self.norm_a = nn.LayerNorm(config.ACOUSTIC_DIM)
        self.norm_l = nn.LayerNorm(config.LINGUISTIC_DIM)

        self.prosodic_acoustic_fusion = nn.Linear(config.ACOUSTIC_DIM * 2, config.ACOUSTIC_DIM)
        self.paralinguistic_text_fusion = nn.Linear(config.LINGUISTIC_DIM * 2, config.LINGUISTIC_DIM)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(config.ACOUSTIC_DIM + config.LINGUISTIC_DIM, 512),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(256, 2),
        )

    def enable_fine_tuning(self):
        if not self.fine_tune_enabled:
            _unfreeze_last_n(self.acoustic_model, "encoder", "layers", config.FINE_TUNE_ACOUSTIC_LAST_N)
            _unfreeze_last_n(self.linguistic_model, "encoder", "layer",  config.FINE_TUNE_LINGUISTIC_LAST_N)
            self.fine_tune_enabled = True
            print(f"✓ Fine-tuning enabled: wav2vec2 last {config.FINE_TUNE_ACOUSTIC_LAST_N}, BERT last {config.FINE_TUNE_LINGUISTIC_LAST_N}")

    def forward(self, acoustic_input, linguistic_input_ids, linguistic_attention_mask,
                prosodic_features, paralinguistic_features):
        a_feat = self.acoustic_model(acoustic_input).last_hidden_state      # (B, Sa, 1024)
        l_feat = self.linguistic_model(input_ids=linguistic_input_ids,
                                       attention_mask=linguistic_attention_mask).last_hidden_state  # (B, St, 768)

        p_vec  = self.prosodic_extractor(prosodic_features)                 # (B, 1024)
        pl_vec = self.paralinguistic_extractor(paralinguistic_features)     # (B, 768)

        p_exp  = p_vec.unsqueeze(1).expand_as(a_feat)
        pl_exp = pl_vec.unsqueeze(1).expand_as(l_feat)

        a_cat = torch.cat([a_feat, p_exp], dim=-1)                          # (B, Sa, 2048)
        l_cat = torch.cat([l_feat, pl_exp], dim=-1)                          # (B, St, 1536)

        a_fused = self.prosodic_acoustic_fusion(a_cat)                      # (B, Sa, 1024)
        l_fused = self.paralinguistic_text_fusion(l_cat)                    # (B, St, 768)

        Fa = self.acoustic_transformer(a_fused)
        Ft = self.linguistic_transformer(l_fused)

        for i in range(config.NUM_ATTENTION_LAYERS):
            if self.training:
                Fat = checkpoint(self.co_attention_acoustic[i], Ft, Fa, use_reentrant=False)  # (B, St, 768)
                Fta = checkpoint(self.co_attention_linguistic[i], Fa, Ft, use_reentrant=False) # (B, Sa, 1024)
            else:
                Fat = self.co_attention_acoustic[i](Ft, Fa)
                Fta = self.co_attention_linguistic[i](Fa, Ft)

            Fa = self.norm_a(Fa + Fta)
            Ft = self.norm_l(Ft + Fat)

        pa = self.pool(Fa.transpose(1, 2)).squeeze(2)
        pl = self.pool(Ft.transpose(1, 2)).squeeze(2)
        logits = self.classifier(torch.cat([pa, pl], dim=1))
        return logits
