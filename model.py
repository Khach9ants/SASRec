import torch
import torch.nn as nn


class SASRec(nn.Module):
    def __init__(self, item_num, config):
        super(SASRec, self).__init__()
        self.item_emb = nn.Embedding(item_num + 1, config.HIDDEN_SIZE, padding_idx=0)
        self.pos_emb = nn.Embedding(config.MAX_LEN, config.HIDDEN_SIZE)
        self.emb_dropout = nn.Dropout(config.DROPOUT_RATE)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.HIDDEN_SIZE, nhead=config.NUM_HEADS,
            dim_feedforward=config.HIDDEN_SIZE * 4, dropout=config.DROPOUT_RATE,
            activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.NUM_BLOCKS)
        self.layer_norm = nn.LayerNorm(config.HIDDEN_SIZE)

    def forward(self, input_ids):
        seq_len = input_ids.size(1)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=input_ids.device) * float('-inf'), diagonal=1)
        padding_mask = (input_ids == 0)

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.item_emb(input_ids) + self.pos_emb(positions)
        x = self.emb_dropout(x)

        x = self.transformer_encoder(x, mask=mask, src_key_padding_mask=padding_mask)
        return self.layer_norm(x)