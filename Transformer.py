# %%
import torch,math,json,jieba,os
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from gensim.models import Word2Vec


# %%
# ==========================================
# 1. 基础组件与数据处理
# ==========================================

def clean_text(text, lang='en'):
    text = text.strip()
    if lang == 'en':
        text = text.lower()
        tokens = word_tokenize(text)
    else:
        tokens = list(jieba.cut(text))
    return tokens

class Vocab:
    def __init__(self, tokens_list, min_freq=2):
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {v: k for k, v in self.itos.items()}
        from collections import Counter
        counts = Counter([t for tokens in tokens_list for t in tokens])
        curr_idx = 4
        for token, freq in counts.items():
            if freq >= min_freq:
                self.stoi[token] = curr_idx
                self.itos[curr_idx] = token
                curr_idx += 1
    def __len__(self): return len(self.itos)
    def encode(self, tokens): return [self.stoi.get(t, 3) for t in tokens]

def load_dataset(file_path, max_len=50):
    src_data, trg_data = [], []
    if not os.path.exists(file_path): return [], []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            en_tok, zh_tok = clean_text(item['en'], 'en'), clean_text(item['zh'], 'zh')
            if len(en_tok) <= max_len and len(zh_tok) <= max_len:
                src_data.append(en_tok); trg_data.append(zh_tok)
    return src_data, trg_data

def get_word2vec_weights(vocab, tokens_list, emb_dim):
    """训练 Word2Vec 并获取权重矩阵用于 Embedding 初始化"""
    w2v_model = Word2Vec(sentences=tokens_list, vector_size=emb_dim, window=5, min_count=1, workers=4)
    weights = torch.randn(len(vocab), emb_dim) * 0.1
    for word, idx in vocab.stoi.items():
        if word in w2v_model.wv:
            weights[idx] = torch.tensor(w2v_model.wv[word].copy())
    return weights


# %%

# ==========================================
# 2. Transformer 模型架构 (支持消融与 Scale)
# ==========================================

class RMSNorm(nn.Module):
    """消融实验：RMSNorm 替代 LayerNorm"""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        norm_x = x.pow(2).mean(-1, keepdim=True)
        return self.weight * x * torch.rsqrt(norm_x + self.eps)

class TransformerNMT(nn.Module):
    def __init__(self, src_v, trg_v, d_model=512, nhead=8, num_layers=6, norm_type="layernorm", pre_src=None, pre_trg=None):
        super().__init__()
        self.d_model = d_model
        # 预训练微调
        self.src_embedding = nn.Embedding.from_pretrained(pre_src, freeze=False) if pre_src is not None else nn.Embedding(src_v, d_model)
        self.trg_embedding = nn.Embedding.from_pretrained(pre_trg, freeze=False) if pre_trg is not None else nn.Embedding(trg_v, d_model)
        
        self.pos_encoder = nn.Parameter(torch.randn(1, 500, d_model))
        
        # 核心 Transformer
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=nhead, num_encoder_layers=num_layers, 
            num_decoder_layers=num_layers, dim_feedforward=d_model*4, batch_first=True,
            norm_first=(norm_type == "rmsnorm")
        )
        
        if norm_type == "rmsnorm":
            for layer in self.transformer.encoder.layers: layer.norm1 = layer.norm2 = RMSNorm(d_model)
            for layer in self.transformer.decoder.layers: layer.norm1 = layer.norm2 = layer.norm3 = RMSNorm(d_model)

        self.fc_out = nn.Linear(d_model, trg_v)

    def forward(self, src, trg, src_p_mask, trg_p_mask, trg_mask):
        src_emb = self.src_embedding(src) + self.pos_encoder[:, :src.size(1), :]
        trg_emb = self.trg_embedding(trg) + self.pos_encoder[:, :trg.size(1), :]
        output = self.transformer(src_emb, trg_emb, tgt_mask=trg_mask, 
                                  src_key_padding_mask=src_p_mask, tgt_key_padding_mask=trg_p_mask)
        return self.fc_out(output)

# %%
# ==========================================
# 3. 推理、评估与优化器
# ==========================================

class NoamOpt:
    """Warmup 学习率调度器"""
    def __init__(self, model_size, factor, warmup, optimizer):
        self.optimizer = optimizer
        self._step = 0; self.warmup = warmup; self.factor = factor; self.model_size = model_size; self._rate = 0
    def step(self):
        self._step += 1
        rate = self.factor * (self.model_size ** (-0.5) * min(self._step**(-0.5), self._step * self.warmup**(-1.5)))
        for p in self.optimizer.param_groups: p['lr'] = rate
        self._rate = rate; self.optimizer.step()

def greedy_decode(model, src_tokens, src_vocab, trg_vocab, device):
    model.eval()
    src_indices = [1] + src_vocab.encode(src_tokens) + [2]
    src_tensor = torch.LongTensor(src_indices).unsqueeze(0).to(device)
    with torch.no_grad():
        memory = model.transformer.encoder(model.src_embedding(src_tensor) + model.pos_encoder[:, :src_tensor.size(1), :])
    
    trg_indices = [1] # <SOS>
    for _ in range(50):
        trg_tensor = torch.LongTensor(trg_indices).unsqueeze(0).to(device)
        trg_mask = nn.Transformer.generate_square_subsequent_mask(len(trg_indices)).to(device)
        with torch.no_grad():
            out = model.transformer.decoder(model.trg_embedding(trg_tensor) + model.pos_encoder[:, :trg_tensor.size(1), :], memory, tgt_mask=trg_mask)
            next_word = model.fc_out(out[:, -1, :]).argmax(1).item()
        trg_indices.append(next_word)
        if next_word == 2: break # <EOS>
    return [trg_vocab.itos[i] for i in trg_indices]

def evaluate_bleu(model, data, src_vocab, trg_vocab, device):
    smoother = SmoothingFunction().method1
    scores = []
    for s_tok, t_tok in data[:200]: # 抽取 200 条进行评估
        pred = greedy_decode(model, s_tok, src_vocab, trg_vocab, device)
        pred_clean = [w for w in pred if w not in ["<SOS>", "<EOS>", "<PAD>"]]
        scores.append(sentence_bleu([t_tok], pred_clean, smoothing_function=smoother))
    return sum(scores) / len(scores) * 100

# %%
# ==========================================
# 4. 实验运行逻辑 (涵盖所有对比维度)
# ==========================================

def run_experiment(config, train_data, val_data, test_data, src_vocab, trg_vocab, device, pre_weights):
    print(f"\n实验: {config['name']} | Model Scale: d={config['d_model']}, layers={config['layers']}")
    
    def collate_fn(batch):
        s = pad_sequence([torch.tensor([1]+src_vocab.encode(x[0])+[2]) for x in batch], batch_first=True, padding_value=0)
        t = pad_sequence([torch.tensor([1]+trg_vocab.encode(x[1])+[2]) for x in batch], batch_first=True, padding_value=0)
        return s, t

    train_loader = DataLoader(train_data, batch_size=config['bs'], shuffle=True, collate_fn=collate_fn)
    
    model = TransformerNMT(len(src_vocab), len(trg_vocab), d_model=config['d_model'], 
                           num_layers=config['layers'], norm_type=config['norm'], 
                           pre_src=pre_weights[0], pre_trg=pre_weights[1]).to(device)
    
    optimizer = NoamOpt(config['d_model'], config['lr_factor'], 4000, optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9))
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    for epoch in range(config['epochs']):
        model.train(); total_loss = 0
        for src, trg in train_loader:
            src, trg = src.to(device), trg.to(device)
            trg_in, trg_out = trg[:, :-1], trg[:, 1:]
            trg_mask = nn.Transformer.generate_square_subsequent_mask(trg_in.size(1)).to(device)
            optimizer.optimizer.zero_grad()
            out = model(src, trg_in, (src==0), (trg_in==0), trg_mask)
            loss = criterion(out.reshape(-1, out.shape[-1]), trg_out.reshape(-1))
            loss.backward(); optimizer.step(); total_loss += loss.item()
        
        val_bleu = evaluate_bleu(model, val_data, src_vocab, trg_vocab, device)
        print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} | Val BLEU: {val_bleu:.2f}")

    test_bleu = evaluate_bleu(model, test_data, src_vocab, trg_vocab, device)
    print(f"最终 TEST BLEU: {test_bleu:.2f}")

# %%
# ==========================================
# 5. 主程序入口
# ==========================================

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载数据集
    train_src, train_trg = load_dataset('dataset/train_10k.jsonl')
    val_src, val_trg = load_dataset('dataset/valid.jsonl')
    test_src, test_trg = load_dataset('dataset/test.jsonl')
    
    src_vocab = Vocab(train_src); trg_vocab = Vocab(train_trg)
    
    # Word2Vec 预训练 (针对 512 维)
    pre_src_512 = get_word2vec_weights(src_vocab, train_src, 512)
    pre_trg_512 = get_word2vec_weights(trg_vocab, train_trg, 512)
    
    # 实验配置对比
    configs = [
        {"name": "Baseline", "d_model": 512, "layers": 6, "norm": "layernorm", "bs": 64, "lr_factor": 1.0, "epochs": 20},
        {"name": "Small_Scale", "d_model": 256, "layers": 3, "norm": "layernorm", "bs": 64, "lr_factor": 1.0, "epochs": 20},
        {"name": "High_LR", "d_model": 512, "layers": 6, "norm": "layernorm", "bs": 64, "lr_factor": 2.0, "epochs": 20},
        {"name": "Large_Batch", "d_model": 512, "layers": 6, "norm": "layernorm", "bs": 128, "lr_factor": 1.0, "epochs": 20},
        {"name": "RMSNorm_Ablation", "d_model": 512, "layers": 6, "norm": "rmsnorm", "bs": 64, "lr_factor": 1.0, "epochs": 20},
    ]

    for cfg in configs:
        # 注意：不同维度的预训练权重需要单独训练，此处为简化逻辑默认使用 512
        p_weights = (pre_src_512, pre_trg_512) if cfg['d_model'] == 512 else (None, None)
        run_experiment(cfg, list(zip(train_src, train_trg)), list(zip(val_src, val_trg)), 
                       list(zip(test_src, test_trg)), src_vocab, trg_vocab, DEVICE, p_weights)