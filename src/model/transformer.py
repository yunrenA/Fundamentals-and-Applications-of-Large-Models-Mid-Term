import torch
import torch.nn as nn
import math
import copy
from typing import Optional

def scaled_dot_product_attention(Q, K, V, mask=None):

    d_k = K.size(-1) 
    
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    
    if mask is not None:

        scores = scores.masked_fill(mask == 0, -1e9)
        
    attn = torch.softmax(scores, dim=-1)
    
    output = torch.matmul(attn, V)
    
    return output, attn

# --- Rotary Position Embedding (RoPE) helpers ---
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate last dimension pairs (x1, x2) -> (-x2, x1)."""
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to tensor x with precomputed cos/sin.

    Shapes:
    - x:   [B, H, L, D]
    - cos: broadcastable to x
    - sin: broadcastable to x
    """
    return (x * cos) + (rotate_half(x) * sin)


class RotaryEmbedding(nn.Module):
    """RoPE embedding cache for a given head dimension.

    Based on GPT-NeoX/LLaMA-style rotary embeddings.
    """

    def __init__(self, dim: int, base: float = 10000.0, max_seq_len: int = 2048, device=None, dtype: torch.dtype = torch.float32):
        super().__init__()
        assert dim % 2 == 0, "RoPE requires even head dimension"
        self.dim = dim
        self.base = base
        self.max_seq_len_cached = 0

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=dtype) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # buffers populated on-demand
        self.register_buffer("cos_cached", torch.empty(0, device=device, dtype=dtype), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0, device=device, dtype=dtype), persistent=False)

        self._set_cos_sin_cache(max_seq_len, device=device, dtype=dtype)

    def _set_cos_sin_cache(self, max_seq_len: int, device=None, dtype: torch.dtype = torch.float32):
        t = torch.arange(max_seq_len, device=device, dtype=dtype)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)  # [L, D/2]
        emb = torch.cat((freqs, freqs), dim=-1)            # [L, D]
        self.cos_cached = emb.cos().to(dtype)
        self.sin_cached = emb.sin().to(dtype)
        self.max_seq_len_cached = max_seq_len

    def get_cos_sin(self, x: torch.Tensor, seqlen: Optional[int] = None):
        L = x.size(-2) if seqlen is None else seqlen
        if L > self.max_seq_len_cached:
            self._set_cos_sin_cache(L, device=x.device, dtype=x.dtype)
        cos = self.cos_cached[:L].to(device=x.device, dtype=x.dtype)
        sin = self.sin_cached[:L].to(device=x.device, dtype=x.dtype)
        # reshape to broadcast over [B, H, L, D]
        view_shape = [1] * (x.dim() - 2) + [L, self.dim]
        cos = cos.view(*view_shape)
        sin = sin.view(*view_shape)
        return cos, sin

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, h, use_rope: bool = False, rope_max_len: int = 2048, rope_base: float = 10000.0):
        super(MultiHeadAttention, self).__init__()
        
        assert d_model % h == 0
        
        self.d_model = d_model  
        self.h = h              
        self.d_k = d_model // h 
        self.d_v = d_model // h 
        
        self.w_q = nn.Linear(d_model, d_model) 
        self.w_k = nn.Linear(d_model, d_model) 
        self.w_v = nn.Linear(d_model, d_model)
        
        self.fc = nn.Linear(d_model, d_model)
        
        self.attention = scaled_dot_product_attention
        
        self.use_rope = use_rope
        if self.use_rope:
            assert self.d_k % 2 == 0, "RoPE requires even head dimension"
            self.rope = RotaryEmbedding(self.d_k, base=rope_base, max_seq_len=rope_max_len)
        else:
            self.rope = None

    def forward(self, q, k, v, mask=None):
        
        batch_size = q.size(0)
        
        Q = self.w_q(q)
        K = self.w_k(k)
        V = self.w_v(v)
        
        Q = Q.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.h, self.d_v).transpose(1, 2)

        # Apply RoPE to Q, K if enabled
        if self.rope is not None:
            cos_q, sin_q = self.rope.get_cos_sin(Q)
            Q = apply_rotary_pos_emb(Q, cos_q, sin_q)
            cos_k, sin_k = self.rope.get_cos_sin(K)
            K = apply_rotary_pos_emb(K, cos_k, sin_k)

        x, attn = self.attention(Q, K, V, mask=mask)
        
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        output = self.fc(x)
        
        return output, attn

class PositionWiseFeedForward(nn.Module):

    def __init__(self, d_model, d_ff):
        super(PositionWiseFeedForward, self).__init__()
        
        self.fc1 = nn.Linear(d_model, d_ff)
        
        self.relu = nn.ReLU()
        
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        
        x = self.fc1(x)
        
        x = self.relu(x)
        
        x = self.fc2(x)
        
        return x
    

class SublayerConnection(nn.Module):

    def __init__(self, d_model, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer_output):

        return self.norm(x + self.dropout(sublayer_output))

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe, persistent=False)

    def forward(self, x):
        
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class EncoderBlock(nn.Module):
    def __init__(self, d_model, h, d_ff, dropout, use_rope: bool = False, rope_max_len: int = 2048, rope_base: float = 10000.0):
        super(EncoderBlock, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, h, use_rope=use_rope, rope_max_len=rope_max_len, rope_base=rope_base)
        self.ffn = PositionWiseFeedForward(d_model, d_ff)
        self.sublayer1 = SublayerConnection(d_model, dropout)
        self.sublayer2 = SublayerConnection(d_model, dropout)
        
    def forward(self, x, mask):
        
        attn_output, _ = self.self_attn(q=x, k=x, v=x, mask=mask)
        
        x = self.sublayer1(x, attn_output)
        
        ffn_output = self.ffn(x)
        
        output = self.sublayer2(x, ffn_output)
        
        return output


class Encoder(nn.Module):
    def __init__(self, d_model, h, d_ff, dropout, num_layers, use_rope: bool = False, rope_max_len: int = 2048, rope_base: float = 10000.0):
        super(Encoder, self).__init__()
        
        self.num_layers = num_layers
        
        block = EncoderBlock(d_model, h, d_ff, dropout, use_rope=use_rope, rope_max_len=rope_max_len, rope_base=rope_base)
        self.layers = nn.ModuleList([copy.deepcopy(block) for _ in range(num_layers)])
        
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask):
        
        for layer in self.layers:
            x = layer(x, mask)
            
        return self.norm(x)
    

class DecoderBlock(nn.Module):
    def __init__(self, d_model, h, d_ff, dropout, use_rope: bool = False, rope_max_len: int = 2048, rope_base: float = 10000.0):
        super(DecoderBlock, self).__init__()
        
        self.self_attn = MultiHeadAttention(d_model, h, use_rope=use_rope, rope_max_len=rope_max_len, rope_base=rope_base)
        self.cross_attn = MultiHeadAttention(d_model, h, use_rope=use_rope, rope_max_len=rope_max_len, rope_base=rope_base)
        self.ffn = PositionWiseFeedForward(d_model, d_ff)
        
        self.sublayer1 = SublayerConnection(d_model, dropout)
        self.sublayer2 = SublayerConnection(d_model, dropout)
        self.sublayer3 = SublayerConnection(d_model, dropout)
        
    def forward(self, x, memory, src_mask, tgt_mask):
        
        # 1. Masked Self-Attention
        self_attn_output, _ = self.self_attn(q=x, k=x, v=x, mask=tgt_mask)
        x = self.sublayer1(x, self_attn_output)
        
        # 2. Cross-Attention
        cross_attn_output, _ = self.cross_attn(q=x, k=memory, v=memory, mask=src_mask)
        x = self.sublayer2(x, cross_attn_output)
        
        # 3. FFN
        ffn_output = self.ffn(x)
        output = self.sublayer3(x, ffn_output)
        
        return output

class Decoder(nn.Module):
    def __init__(self, d_model, h, d_ff, dropout, num_layers, use_rope: bool = False, rope_max_len: int = 2048, rope_base: float = 10000.0):
        super(Decoder, self).__init__()
        
        self.num_layers = num_layers
        
        block = DecoderBlock(d_model, h, d_ff, dropout, use_rope=use_rope, rope_max_len=rope_max_len, rope_base=rope_base)
        self.layers = nn.ModuleList([copy.deepcopy(block) for _ in range(num_layers)])
        
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, memory, src_mask, tgt_mask):
        
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
            
        return self.norm(x)



class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, h, d_ff,
                 dropout, num_layers, use_rope: bool = False, rope_max_len: int = 2048, rope_base: float = 10000.0,
                 disable_positional_encoding: bool = False):
        super(Transformer, self).__init__()

        self.d_model = d_model
        self.use_rope = use_rope
        self.disable_positional_encoding = disable_positional_encoding
        
        self.src_embed = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model)
        # 位置编码策略：
        # 1. use_rope=True -> 不使用加性正弦位置编码
        # 2. disable_positional_encoding=True -> 不使用任何位置编码（消融）
        # 3. 否则使用标准正弦位置编码
        if self.use_rope or self.disable_positional_encoding:
            self.pos_enc = None
        else:
            self.pos_enc = PositionalEncoding(d_model, dropout)
        
        self.encoder = Encoder(d_model, h, d_ff, dropout, num_layers, use_rope=use_rope, rope_max_len=rope_max_len, rope_base=rope_base)
        self.decoder = Decoder(d_model, h, d_ff, dropout, num_layers, use_rope=use_rope, rope_max_len=rope_max_len, rope_base=rope_base)
        
        self.generator = nn.Linear(d_model, tgt_vocab_size)
        
        self._initialize_weights()

    def _initialize_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, tgt, src_mask, tgt_mask):
        src_embedded = self.src_embed(src) * math.sqrt(self.d_model)
        if self.pos_enc is not None:
            src_embedded = self.pos_enc(src_embedded)
        memory = self.encoder(src_embedded, src_mask)
        
        tgt_embedded = self.tgt_embed(tgt) * math.sqrt(self.d_model)
        if self.pos_enc is not None:
            tgt_embedded = self.pos_enc(tgt_embedded)
        decoder_output = self.decoder(tgt_embedded, memory, src_mask, tgt_mask)
        
        output = self.generator(decoder_output)
        
        return output

    @staticmethod
    def create_src_mask(src, pad_idx):

        return (src != pad_idx).unsqueeze(1).unsqueeze(2)

    @staticmethod
    def create_tgt_mask(tgt, pad_idx):

        tgt_pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)
        

        tgt_len = tgt.size(1)
        future_mask = torch.tril(torch.ones((tgt_len, tgt_len), device=tgt.device)).bool()
        
        return tgt_pad_mask & future_mask