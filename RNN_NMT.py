import json
import torch
import jieba
import re
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from torch.nn.utils.rnn import pad_sequence

# --- 1. 数据清洗与分词 ---
def clean_text(text, lang='en'):
    # 移除非法字符，仅保留基本标点和文字
    text = text.strip()
    if lang == 'en':
        text = text.lower()
        # 简单的英文分词：按空格和标点
        tokens = re.findall(r"[\w']+|[.,!?;]", text)
    else:
        # 使用 jieba 进行中文分词
        tokens = list(jieba.cut(text))
    return tokens

class Vocab:
    def __init__(self, tokens_list, min_freq=2):
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {v: k for k, v in self.itos.items()}
        
        # 过滤低频词
        counts = Counter([t for tokens in tokens_list for t in tokens])
        curr_idx = 4
        for token, freq in counts.items():
            if freq >= min_freq:
                self.stoi[token] = curr_idx
                self.itos[curr_idx] = token
                curr_idx += 1
    
    def __len__(self): return len(self.itos)

    def encode(self, tokens):
        return [self.stoi.get(t, self.stoi["<UNK>"]) for t in tokens]

# --- 2. Dataset 定义 ---
class TranslationDataset(Dataset):
    def __init__(self, file_path, src_vocab=None, trg_vocab=None, max_len=50):
        self.data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                # 清洗并分词
                en_tokens = clean_text(item['en'], 'en')
                zh_tokens = clean_text(item['zh'], 'zh')
                
                # 截断过长句子 (图片3要求)
                if len(en_tokens) <= max_len and len(zh_tokens) <= max_len:
                    self.data.append((en_tokens, zh_tokens))
        
        # 构建词汇表 (仅在训练集上执行)
        if src_vocab is None:
            self.src_vocab = Vocab([d[0] for d in self.data])
            self.trg_vocab = Vocab([d[1] for d in self.data])
        else:
            self.src_vocab = src_vocab
            self.trg_vocab = trg_vocab

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        src, trg = self.data[idx]
        # 添加 SOS 和 EOS
        src_encoded = [self.src_vocab.stoi["<SOS>"]] + self.src_vocab.encode(src) + [self.src_vocab.stoi["<EOS>"]]
        trg_encoded = [self.trg_vocab.stoi["<SOS>"]] + self.trg_vocab.encode(trg) + [self.trg_vocab.stoi["<EOS>"]]
        return torch.tensor(src_encoded), torch.tensor(trg_encoded)

def collate_fn(batch):
    src_list, trg_list = zip(*batch)
    return pad_sequence(src_list, padding_value=0, batch_first=True), \
           pad_sequence(trg_list, padding_value=0, batch_first=True)

import torch.nn as nn
import torch.nn.functional as F
import random

# --- Encoder ---
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim, n_layers=2, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        # 使用 GRU 或 LSTM (图片1要求)
        self.rnn = nn.GRU(emb_dim, hid_dim, n_layers, dropout=dropout, batch_first=True)
        
    def forward(self, src):
        # src: [batch, src_len]
        embedded = self.embedding(src)
        outputs, hidden = self.rnn(embedded) 
        # outputs: [batch, src_len, hid_dim] - 供 Attention 使用
        # hidden: [n_layers, batch, hid_dim]
        return outputs, hidden

# --- Attention ---
class Attention(nn.Module):
    def __init__(self, hid_dim, method="additive"):
        super().__init__()
        self.method = method
        if method == "additive":
            self.attn = nn.Linear(hid_dim * 2, hid_dim)
            self.v = nn.Linear(hid_dim, 1, bias=False)
        elif method == "multiplicative":
            self.attn = nn.Linear(hid_dim, hid_dim)

    def forward(self, hidden, encoder_outputs):
        # hidden: [batch, hid_dim] (decoder current hidden)
        # encoder_outputs: [batch, src_len, hid_dim]
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]
        
        if self.method == "dot":
            # Dot-product: score = h_t^T * h_s
            attn_scores = torch.bmm(encoder_outputs, hidden.unsqueeze(2)).squeeze(2)
        elif self.method == "multiplicative":
            # Multiplicative: score = h_t^T * W * h_s
            projected = self.attn(encoder_outputs)
            attn_scores = torch.bmm(projected, hidden.unsqueeze(2)).squeeze(2)
        else: # additive
            # Additive: score = v^T * tanh(W * [h_t; h_s])
            h_repeated = hidden.unsqueeze(1).repeat(1, src_len, 1)
            combined = torch.cat((h_repeated, encoder_outputs), dim=2)
            energy = torch.tanh(self.attn(combined))
            attn_scores = self.v(energy).squeeze(2)

        return F.softmax(attn_scores, dim=1)

# --- Decoder ---
class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, n_layers=2, dropout=0.1, attn_method="additive"):
        super().__init__()
        self.output_dim = output_dim
        self.attention = Attention(hid_dim, attn_method)
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim + hid_dim, hid_dim, n_layers, dropout=dropout, batch_first=True)
        self.fc_out = nn.Linear(emb_dim + hid_dim * 2, output_dim)
        
    def forward(self, input, hidden, encoder_outputs):
        # input: [batch] (单个 token)
        input = input.unsqueeze(1)
        embedded = self.embedding(input) # [batch, 1, emb_dim]
        
        # 取最后一层的隐藏状态计算 Attention
        a = self.attention(hidden[-1], encoder_outputs) # [batch, src_len]
        a = a.unsqueeze(1)
        weighted = torch.bmm(a, encoder_outputs) # [batch, 1, hid_dim]
        
        rnn_input = torch.cat((embedded, weighted), dim=2)
        output, hidden = self.rnn(rnn_input, hidden)
        
        # 输出层拼接 embedding, weighted context 和 rnn output
        prediction = self.fc_out(torch.cat((output, weighted, embedded), dim=2).squeeze(1))
        return prediction, hidden

# --- Seq2Seq Wrapper ---
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        # Teacher Forcing 策略 (图片1要求)
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim
        
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        enc_outputs, hidden = self.encoder(src)
        
        input = trg[:, 0] # <SOS>
        for t in range(1, trg_len):
            output, hidden = self.decoder(input, hidden, enc_outputs)
            outputs[:, t] = output
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            # Free Running vs Teacher Forcing
            input = trg[:, t] if teacher_force else top1
            
        return outputs   

import torch.optim as optim
import time

def train_epoch(model, iterator, optimizer, criterion, clip, tf_ratio):
    model.train()
    epoch_loss = 0
    
    for i, (src, trg) in enumerate(iterator):
        src, trg = src.to(device), trg.to(device)
        
        optimizer.zero_grad()
        
        # 这里的 tf_ratio 决定了使用 Teacher Forcing 还是 Free Running
        output = model(src, trg, teacher_forcing_ratio=tf_ratio)
        
        # output: [batch, trg_len, output_dim]
        # trg: [batch, trg_len]
        output_dim = output.shape[-1]
        
        # 展平以计算交叉熵损失 (忽略第一个 <SOS>)
        output = output[:, 1:].reshape(-1, output_dim)
        trg = trg[:, 1:].reshape(-1)
        
        loss = criterion(output, trg)
        loss.backward()
        
        # 梯度裁剪防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        
        epoch_loss += loss.item()
        
    return epoch_loss / len(iterator)

def evaluate(model, iterator, criterion):
    model.eval()
    epoch_loss = 0
    with torch.no_grad():
        for i, (src, trg) in enumerate(iterator):
            src, trg = src.to(device), trg.to(device)
            
            # 评估阶段永远使用 Free Running (tf_ratio = 0)
            output = model(src, trg, teacher_forcing_ratio=0)
            
            output_dim = output.shape[-1]
            output = output[:, 1:].reshape(-1, output_dim)
            trg = trg[:, 1:].reshape(-1)
            
            loss = criterion(output, trg)
            epoch_loss += loss.item()
            
    return epoch_loss / len(iterator)


# 配置参数
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_EPOCHS = 10
CLIP = 1
LEARNING_RATE = 0.001
TF_RATIO = 0.5  # 可以对比 1.0 (纯 Teacher Forcing) 和 0.0 (纯 Free Running)

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss(ignore_index=src_vocab.stoi["<PAD>"])

best_valid_loss = float('inf')

for epoch in range(N_EPOCHS):
    # 训练
    train_loss = train_epoch(model, train_loader, optimizer, criterion, CLIP, TF_RATIO)
    # 验证
    valid_loss = evaluate(model, val_loader, criterion)
    
    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        torch.save(model.state_dict(), 'nmt-model.pt')
    
    print(f'Epoch: {epoch+1:02} | Train Loss: {train_loss:.3f} | Val Loss: {valid_loss:.3f}')