import torch,time
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math
import json
import jieba
import os
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from gensim.models import Word2Vec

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
    """训练 Word2Vec 并获取权重"""
    w2v_model = Word2Vec(sentences=tokens_list, vector_size=emb_dim, window=5, min_count=1, workers=4)
    weights = torch.randn(len(vocab), emb_dim) * 0.1
    for word, idx in vocab.stoi.items():
        if word in w2v_model.wv:
            weights[idx] = torch.tensor(w2v_model.wv[word].copy())
    return weights

# ==========================================
# 2. Transformer 模型架构 (GPU 优化版)
# ==========================================

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.register_parameter("bias", None) # 核心修正：添加 bias 属性，设为 None 以兼容 Transformer 内部检查

    def forward(self, x):
        # 使用更高效的写法提高 GPU 利用率
        norm_x = x.pow(2).mean(-1, keepdim=True)
        return self.weight * x * torch.rsqrt(norm_x + self.eps)

class TransformerNMT(nn.Module):
    def __init__(self, src_v, trg_v, d_model=512, nhead=8, num_layers=6, norm_type="layernorm", pre_src=None, pre_trg=None):
        super().__init__()
        self.d_model = d_model
        # GPU 加速：Embedding 初始化
        self.src_embedding = nn.Embedding.from_pretrained(pre_src, freeze=False) if pre_src is not None else nn.Embedding(src_v, d_model)
        self.trg_embedding = nn.Embedding.from_pretrained(pre_trg, freeze=False) if pre_trg is not None else nn.Embedding(trg_v, d_model)
        
        # 使用 Parameter 确保位置编码随模型一起移动到 GPU
        self.pos_encoder = nn.Parameter(torch.randn(1, 500, d_model))
        
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=nhead, num_encoder_layers=num_layers, 
            num_decoder_layers=num_layers, dim_feedforward=d_model*4, batch_first=True,
            norm_first=(norm_type == "rmsnorm")
        )
        
        if norm_type == "rmsnorm":
            for layer in self.transformer.encoder.layers: layer.norm1 = layer.norm2 = RMSNorm(d_model)
            for layer in self.transformer.decoder.layers: layer.norm1 = layer.norm2 = layer.norm3 = RMSNorm(d_model)

        self.fc_out = nn.Linear(d_model, trg_v)

    # 在 TransformerNMT 的 forward 中
    def forward(self, src, trg, src_p_mask, trg_p_mask, trg_mask):
        src_emb = self.src_embedding(src) + self.pos_encoder[:, :src.size(1), :]
        trg_emb = self.trg_embedding(trg) + self.pos_encoder[:, :trg.size(1), :]
        
        # 显式传递所有 mask，并确保它们是 Bool 类型（PyTorch 推荐）
        output = self.transformer(
            src_emb, trg_emb, 
            tgt_mask=trg_mask,
            src_key_padding_mask=src_p_mask.bool(), 
            tgt_key_padding_mask=trg_p_mask.bool()
        )
        return self.fc_out(output)

# ==========================================
# 3. 优化器与推理 (GPU 兼容)
# ==========================================

class NoamOpt:
    def __init__(self, model_size, factor, warmup, optimizer):
        self.optimizer = optimizer
        self._step = 0; self.warmup = warmup; self.factor = factor; self.model_size = model_size; self._rate = 0
    
    # 修复核心：让 GradScaler 能够访问到内部优化器的参数组
    @property
    def param_groups(self):
        return self.optimizer.param_groups

    def step(self):
        self._step += 1
        rate = self.factor * (self.model_size ** (-0.5) * min(self._step**(-0.5), self._step * self.warmup**(-1.5)))
        for p in self.optimizer.param_groups: p['lr'] = rate
        self._rate = rate
        self.optimizer.step()

    def zero_grad(self, set_to_none=False): # 增加高性能选项
        self.optimizer.zero_grad(set_to_none=set_to_none)

def greedy_decode(model, src_tokens, src_vocab, trg_vocab, device):
    model.eval()
    src_indices = [1] + src_vocab.encode(src_tokens) + [2]
    src_tensor = torch.LongTensor(src_indices).unsqueeze(0).to(device)
    
    # 修复点 1：推理也建议开启 autocast，保持与训练一致，并提升速度
    with torch.no_grad(), torch.cuda.amp.autocast():
        src_emb = model.src_embedding(src_tensor) + model.pos_encoder[:, :src_tensor.size(1), :]
        
        # 修复点 2：明确传入 src_key_padding_mask，防止 transformer 内部检查 NoneType
        # 对于单条样本推理，mask 全为 False
        src_mask = torch.zeros((1, src_tensor.size(1)), dtype=torch.bool).to(device)
        memory = model.transformer.encoder(src_emb, src_key_padding_mask=src_mask)
    
        trg_indices = [1]
        for _ in range(50):
            trg_tensor = torch.LongTensor(trg_indices).unsqueeze(0).to(device)
            # 确保 mask 在正确的设备上
            trg_mask = nn.Transformer.generate_square_subsequent_mask(len(trg_indices)).to(device)
            
            trg_emb = model.trg_embedding(trg_tensor) + model.pos_encoder[:, :trg_tensor.size(1), :]
            # 明确传入所有的 mask 参数
            out = model.transformer.decoder(trg_emb, memory, tgt_mask=trg_mask)
            
            # 这里的 fc_out 也要在 autocast 内
            next_word = model.fc_out(out[:, -1, :]).argmax(1).item()
            trg_indices.append(next_word)
            if next_word == 2: break
            
    return [trg_vocab.itos[i] for i in trg_indices]

def evaluate_loss(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad(), torch.cuda.amp.autocast():
        for src, trg in data_loader:
            src, trg = src.to(device, non_blocking=True), trg.to(device, non_blocking=True)
            trg_in, trg_out = trg[:, :-1], trg[:, 1:]
            trg_mask = nn.Transformer.generate_square_subsequent_mask(trg_in.size(1)).to(device)
            
            out = model(src, trg_in, (src==0), (trg_in==0), trg_mask)
            loss = criterion(out.reshape(-1, out.shape[-1]), trg_out.reshape(-1))
            total_loss += loss.item()
    return total_loss / len(data_loader)
# ==========================================
# 4. 实验运行逻辑 (GPU 加速版)
# ==========================================
def run_experiment(config, train_data, val_data, test_data, src_vocab, trg_vocab, device, pre_weights):
    print(f"\n{'='*20}\nExperiment: {config['name']} | Device : {device}\n{'='*20}")
    
    def collate_fn(batch):
        s = pad_sequence([torch.tensor([1]+src_vocab.encode(x[0])+[2], dtype=torch.long) for x in batch], batch_first=True, padding_value=0)
        t = pad_sequence([torch.tensor([1]+trg_vocab.encode(x[1])+[2], dtype=torch.long) for x in batch], batch_first=True, padding_value=0)
        return s, t

    # DataLoader 优化
    train_loader = DataLoader(train_data, batch_size=config['bs'], shuffle=True, collate_fn=collate_fn, 
                              pin_memory=True, num_workers=4, persistent_workers=True)
    val_loader = DataLoader(val_data, batch_size=config['bs'], collate_fn=collate_fn, pin_memory=True)
    test_loader = DataLoader(test_data, batch_size=config['bs'], collate_fn=collate_fn, pin_memory=True)

    model = TransformerNMT(len(src_vocab), len(trg_vocab), d_model=config['d_model'], 
                           num_layers=config['layers'], norm_type=config['norm'], 
                           pre_src=pre_weights[0], pre_trg=pre_weights[1]).to(device)
    
    optimizer = NoamOpt(config['d_model'], config['lr_factor'], 4000, 
                        optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9))
    criterion = nn.CrossEntropyLoss(ignore_index=0).to(device)
    scaler = torch.cuda.amp.GradScaler()

    best_val_loss = float('inf')
    save_path = f"best_model_{config['name'].lower()}.pth"

    # --- 训练循环 ---
    begin = time.time()
    for epoch in range(config['epochs']):
        model.train()
        train_loss = 0
        for src, trg in train_loader:
            src, trg = src.to(device, non_blocking=True), trg.to(device, non_blocking=True)
            trg_in, trg_out = trg[:, :-1], trg[:, 1:]
            
            trg_mask = nn.Transformer.generate_square_subsequent_mask(trg_in.size(1)).to(device)
            
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                out = model(src, trg_in, (src==0), (trg_in==0), trg_mask)
                loss = criterion(out.reshape(-1, out.shape[-1]), trg_out.reshape(-1))
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()

        # 每个 Epoch 验证一次
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        print(f"Epoch {epoch+1:02d} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss:.4f}")

        # 保存最优模型权重
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print(f"  --> Saved the best model (epoch : {epoch})")
    end = time.time()
    print(f'Training time : {end-begin} seconds')

    # --- 测试阶段 ---
    print(f"\nLoading the beat model and evaluate on testset...")
    model.load_state_dict(torch.load(save_path))
    
    # 1. 计算测试集 Loss
    final_test_loss = evaluate_loss(model, test_loader, criterion, device)
    
    # 2. 计算测试集 BLEU (取前 200 条以平衡时间)
    test_scores = []
    smoother = SmoothingFunction().method1
    model.eval()
    for s_tok, t_tok in test_data[:200]:
        pred = greedy_decode(model, s_tok, src_vocab, trg_vocab, device)
        pred_clean = [w for w in pred if w not in ["<SOS>", "<EOS>", "<PAD>"]]
        test_scores.append(sentence_bleu([t_tok], pred_clean, smoothing_function=smoother))

    print(f"\nresults [{config['name']}]:")
    print(f"- Final Loss on Testset: {final_test_loss:.4f}")
    print(f"- Final TEST BLEU: {sum(test_scores)/len(test_scores)*100:.2f}")
    print(f"- Saved model to {save_path}")

# ==========================================
# 5. 执行实验对比
# ==========================================

if __name__ == "__main__":
    # GPU 自动检测
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"GPU : {torch.cuda.get_device_name(0)}")
    
    # 数据加载
    train_src, train_trg = load_dataset('dataset/train_10k.jsonl')
    val_src, val_trg = load_dataset('dataset/valid.jsonl')
    test_src, test_trg = load_dataset('dataset/test.jsonl')
    
    src_vocab = Vocab(train_src); trg_vocab = Vocab(train_trg)
    
    # 提前准备预训练权重 (搬运到 CPU tensor，模型初始化时会自动搬运到 GPU)
    pre_src_512 = get_word2vec_weights(src_vocab, train_src, 512)
    pre_trg_512 = get_word2vec_weights(trg_vocab, train_trg, 512)
    
    # 超参数与架构消融对比配置
    configs = [
        {"name": "Baseline", "d_model": 512, "layers": 6, "norm": "layernorm", "bs": 128, "lr_factor": 1.0, "epochs": 20},
        {"name": "Batch_256", "bs": 256, "d_model": 512, "layers": 6, "norm": "layernorm", "lr_factor": 1.0, "epochs": 20},
        {"name": "SmallScale", "d_model": 256, "layers": 3, "norm": "layernorm", "bs": 128, "lr_factor": 1.0, "epochs": 20},
        {"name": "RMSNorm", "norm": "rmsnorm", "d_model": 512, "layers": 6, "bs": 128, "lr_factor": 1.0, "epochs": 20},
    ]

    for cfg in configs:
        p_weights = (pre_src_512, pre_trg_512) if cfg['d_model'] == 512 else (None, None)
        run_experiment(cfg, list(zip(train_src, train_trg)), list(zip(val_src, val_trg)), 
                       list(zip(test_src, test_trg)), src_vocab, trg_vocab, DEVICE, p_weights)