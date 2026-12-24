import torch
import torch.nn as nn
from torch.nn import functional as F
from config.settings import settings

class CausalSelfAttention(nn.Module):
    """ Multi-head causal self-attention layer built from scratch """
    def __init__(self):
        super().__init__()
        assert settings.N_EMBD % settings.N_HEAD == 0
        
        self.c_attn = nn.Linear(settings.N_EMBD, 3 * settings.N_EMBD, bias=False)
        
        self.c_proj = nn.Linear(settings.N_EMBD, settings.N_EMBD)
        
        
        self.register_buffer("bias", torch.tril(torch.ones(settings.BLOCK_SIZE, settings.BLOCK_SIZE))
                                     .view(1, 1, settings.BLOCK_SIZE, settings.BLOCK_SIZE))
        
        self.n_head = settings.N_HEAD
        self.n_embd = settings.N_EMBD

    def forward(self, x):
        B, T, C = x.size() 

        
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        
        att = (q @ k.transpose(-2, -1)) * (1.0 / (k.size(-1) ** 0.5))
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        
        y = att @ v 
        y = y.transpose(1, 2).contiguous().view(B, T, C) 

        
        y = self.c_proj(y)
        return y

class FeedForward(nn.Module):
    """ A simple linear layer followed by a non-linearity """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(settings.N_EMBD, 4 * settings.N_EMBD),
            nn.ReLU(),
            nn.Linear(4 * settings.N_EMBD, settings.N_EMBD),
        )

    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    """ Bridges communication followed by calculation with residual additions """
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(settings.N_EMBD)
        self.attn = CausalSelfAttention()
        self.ln2 = nn.LayerNorm(settings.N_EMBD)
        self.ffwd = FeedForward()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class CustomGPTModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        
        
        self.token_embedding_table = nn.Embedding(self.vocab_size, settings.N_EMBD)
        
        
        self.position_embedding_table = nn.Embedding(settings.BLOCK_SIZE, settings.N_EMBD)
        
        
        self.blocks = nn.Sequential(*[TransformerBlock() for _ in range(settings.N_LAYER)])
        self.ln_f = nn.LayerNorm(settings.N_EMBD) 
        self.lm_head = nn.Linear(settings.N_EMBD, self.vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.size()

        
        tok_emb = self.token_embedding_table(idx) # (B, T, n_embd)
        
        
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        
        x = tok_emb + pos_emb 
        x = self.blocks(x) 
        x = self.ln_f(x) 
        logits = self.lm_head(x) 

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        
        for _ in range(max_new_tokens):
            
            idx_cond = idx[:, -settings.BLOCK_SIZE:]
            
            logits, _ = self(idx_cond)
            
            logits = logits[:, -1, :] 
            
            probs = F.softmax(logits, dim=-1) 
            
            idx_next = torch.multinomial(probs, num_samples=1) 
            
            idx = torch.cat((idx, idx_next), dim=1) 
        return idx