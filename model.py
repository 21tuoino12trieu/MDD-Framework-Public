import torch
from torch import nn
from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel


class PhoneCNNStack(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.net(x.transpose(1, 2)).transpose(1, 2)
        return x + residual


class PhoneRNNStack(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            bidirectional=True,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x, _ = self.bilstm(x)
        x = self.norm(x + residual)
        return self.dropout(x)


class PhoneticEncoder(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.cnn = PhoneCNNStack(hidden_dim=hidden_dim, dropout=dropout)
        self.rnn = PhoneRNNStack(hidden_dim=hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)
        x = self.rnn(x)
        return x


class LinguisticEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        pad_token_id: int,
        embedding_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_token_id)
        self.bilstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim // 2,
            bidirectional=True,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = self.embedding(x.long())
        x, _ = self.bilstm(x)
        x = self.norm(x)
        return self.dropout(x)


class PL(Wav2Vec2PreTrainedModel):
    def __init__(
        self,
        config,
        vocab_size: int,
        pad_token_id: int = 0,
        dropout: float = 0.2,
        num_attention_heads: int = 16,
    ):
        super().__init__(config)
        hidden_dim = config.hidden_size
        while hidden_dim % num_attention_heads != 0 and num_attention_heads > 1:
            num_attention_heads //= 2

        self.pad_token_id = pad_token_id
        self.use_backbone_attention_mask = getattr(config, "feat_extract_norm", "group") == "layer"

        self.wav2vec2 = Wav2Vec2Model(config)
        self.phonetic_encoder = PhoneticEncoder(hidden_dim=hidden_dim, dropout=dropout)
        self.linguistic_encoder = LinguisticEncoder(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            pad_token_id=pad_token_id,
            dropout=dropout,
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, vocab_size)

        self.post_init()

    def freeze_feature_extractor(self):
        self.wav2vec2.feature_extractor._freeze_parameters()

    def _build_linguistic_padding_mask(self, linguistic: torch.Tensor) -> torch.Tensor:
        key_padding_mask = linguistic.eq(self.pad_token_id)
        all_pad_rows = key_padding_mask.all(dim=1)
        if all_pad_rows.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_pad_rows, 0] = False
        return key_padding_mask

    def forward(
        self,
        input_values: torch.Tensor,
        linguistic: torch.Tensor,
        attention_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        backbone_attention_mask = attention_mask if self.use_backbone_attention_mask else None
        phonetic = self.wav2vec2(
            input_values,
            attention_mask=backbone_attention_mask,
        ).last_hidden_state
        phonetic = self.phonetic_encoder(phonetic)

        linguistic_states = self.linguistic_encoder(linguistic)
        key_padding_mask = self._build_linguistic_padding_mask(linguistic)
        attn_output, _ = self.cross_attention(
            query=phonetic,
            key=linguistic_states,
            value=linguistic_states,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )

        fused = torch.cat((phonetic, attn_output), dim=-1)
        fused = self.fusion(fused)
        return self.classifier(fused)
