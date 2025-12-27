# %% [markdown]
# # 1. Midterm & Final Homework
# ## 1.1 RNNN-NMT code structure
# ### 1.1.1 Import requied modules
# In this section we selected the Word2Vec as the embedding method, the GRU as the basic RNN modules.

# %%
import json, torch, random,re,jieba,nltk
from nltk.tokenize import word_tokenize
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import numpy as np
from collections import Counter
from gensim.models import Word2Vec
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# %% [markdown]
# ### 1.1.2 Text processing
# This section includes 4 parst:
# - Data Cleaning
# - Tokenization
# - Vocabulary Construction
# - Word Embedding Initialization
# - Read Data

# %% [markdown]
# #### a. Data cleaning & Tokenization
# In this section we will clean and tokenize input text by removing illegal characters and splitting it into meaningful units (tokens) based on the specified language. NLTK is used for English tokenization and jieba is used for Chinese.

# %%

def clean_text(text, lang='en'):
    text = text.strip()
    if lang == 'en':
        text = text.lower()
        tokens = word_tokenize(text)
    else:
        tokens = list(jieba.cut(text))
    return tokens

# %% [markdown]
# #### b. Vocabulary Construction
# In this section we will define a vocabulary class that maps or tokens to numerical indices. The class is initialized with a list of tokenized sentences (tokens_list) and a minimum frequency threshold (min_freq, defaulting to 2). It starts by creating two dictionaries: itos(index-to-string) for looking up a token by its index, pre-populated with four special tokens (<PAD>, <SOS>, <EOS>, <UNK>), and stoi(string-to-index) for finding the index of a token, which is the inverse of itos. The code then counts the frequency of each token in the input data. Tokens that meet or exceed the min_freqthreshold are added to the vocabulary, assigned sequential indices starting from 4. The encodemethod converts a list of tokens into a list of their corresponding indices, using the index of <UNK>(3) for any token not found in the vocabulary.

# %%
class Vocab:
    def __init__(self, tokens_list, min_freq=2):
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {v: k for k, v in self.itos.items()}
        counts = Counter([t for tokens in tokens_list for t in tokens])
        curr_idx = 4
        for token, freq in counts.items():
            if freq >= min_freq:
                self.stoi[token] = curr_idx
                self.itos[curr_idx] = token
                curr_idx += 1
    
    def __len__(self): return len(self.itos)
    def encode(self, tokens): return [self.stoi.get(t, 3) for t in tokens]

# %% [markdown]
# #### c. Word embedding
# Training Word2Vec and generate the weights metrix.

# %%
def get_word2vec_weights(vocab, tokens_list, emb_dim):

    print(f"Training Word2Vec (dim={emb_dim})...")
    w2v_model = Word2Vec(sentences=tokens_list, vector_size=emb_dim, 
                         window=5, min_count=1, workers=4)
    
    weights = torch.randn(len(vocab), emb_dim) * 0.1
    
    found_cnt = 0
    for word, idx in vocab.stoi.items():
        if word in w2v_model.wv:
            weights[idx] = torch.tensor(w2v_model.wv[word])
            found_cnt += 1
            
    print(f"Pretrained vectors found for {found_cnt}/{len(vocab)} tokens.")
    return weights

# %% [markdown]
# #### c. Read data from dataset
# In this section, we read data from "filoe_path" and take data cleaning, tokenization and construct a vocabulary list.

# %%
def load_dataset(file_path, max_len=50):
    src_data, trg_data = [], []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            en_tok, zh_tok = clean_text(item['en'], 'en'), clean_text(item['zh'], 'zh')
            # 过滤或截断过长句子
            if len(en_tok) <= max_len and len(zh_tok) <= max_len:
                src_data.append(en_tok)
                trg_data.append(zh_tok)
    return src_data, trg_data

# %% [markdown]
# ### 1.1.3 Build a RNN-based NMT
# In this section i implements a sequence-to-sequence (Seq2Seq) model with an additive attention mechanism for machine translation. The encoder processes the input sequence using a GRU to generate hidden states, while the decoder utilizes attention to dynamically focus on relevant parts of the input during each step of output generation. The model supports teacher forcing during training to stabilize learning.We also can chose different alignment function in class Attention.

# %%
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim, n_layers=2, dropout=0.2, pretrained_weights=None):
        super().__init__()
        if pretrained_weights is not None:
            self.embedding = nn.Embedding.from_pretrained(pretrained_weights, freeze=False)
        else:
            self.embedding = nn.Embedding(input_dim, emb_dim)
            
        self.rnn = nn.GRU(emb_dim, hid_dim, n_layers, dropout=dropout, batch_first=True)
        
    def forward(self, src):
        embedded = self.embedding(src)
        outputs, hidden = self.rnn(embedded)
        return outputs, hidden

class Attention(nn.Module):
    def __init__(self, hid_dim, method="additive"):
        super().__init__()
        self.method = method
        
        if method == "multiplicative":
            # score(s_t, h_i) = s_t^T * W * h_i
            self.attn = nn.Linear(hid_dim, hid_dim, bias=False)
        elif method == "additive":
            # score(s_t, h_i) = v^T * tanh(W * [s_t; h_i])
            self.attn = nn.Linear(hid_dim * 2, hid_dim)
            self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]

        if self.method == "dot":
            # 1. Dot-product: 
            # [batch, 1, hid_dim] * [batch, hid_dim, src_len] -> [batch, 1, src_len]
            hidden_unsqueezed = hidden.unsqueeze(1) 
            energy = torch.bmm(hidden_unsqueezed, encoder_outputs.transpose(1, 2)).squeeze(1)

        elif self.method == "multiplicative":
            # 2. Multiplicative (Luong Attention): s_t^T * W * h_i
            projected_encoder = self.attn(encoder_outputs) # [batch, src_len, hid_dim]
            hidden_unsqueezed = hidden.unsqueeze(2) # [batch, hid_dim, 1]
            energy = torch.bmm(projected_encoder, hidden_unsqueezed).squeeze(2)

        elif self.method == "additive":
            # 3. Additive (Bahdanau Attention): v^T * tanh(W * [h_t; h_s])
            h_rep = hidden.unsqueeze(1).repeat(1, src_len, 1) # [batch, src_len, hid_dim]
            combined = torch.cat((h_rep, encoder_outputs), dim=2) # [batch, src_len, hid_dim * 2]
            energy = torch.tanh(self.attn(combined)) # [batch, src_len, hid_dim]
            energy = self.v(energy).squeeze(2) # [batch, src_len]

        return torch.softmax(energy, dim=1)
    
class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, n_layers=2, dropout=0.2, pretrained_weights=None):
        super().__init__()
        self.output_dim = output_dim
        self.attention = Attention(hid_dim)

        if pretrained_weights is not None:
            self.embedding = nn.Embedding.from_pretrained(pretrained_weights, freeze=False)
        else:
            self.embedding = nn.Embedding(output_dim, emb_dim)
            
        self.rnn = nn.GRU(emb_dim + hid_dim, hid_dim, n_layers, dropout=dropout, batch_first=True)
        self.fc_out = nn.Linear(emb_dim + hid_dim * 2, output_dim)
        
    def forward(self, input, hidden, encoder_outputs):
        input = input.unsqueeze(1)
        embedded = self.embedding(input)
        a = self.attention(hidden[-1], encoder_outputs).unsqueeze(1)
        weighted = torch.bmm(a, encoder_outputs)
        rnn_input = torch.cat((embedded, weighted), dim=2)
        output, hidden = self.rnn(rnn_input, hidden)
        prediction = self.fc_out(torch.cat((output, weighted, embedded), dim=2).squeeze(1))
        return prediction, hidden

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, tf_ratio=0.5):
        
        batch_size, trg_len = trg.shape[0], trg.shape[1]
        outputs = torch.zeros(batch_size, trg_len, self.decoder.output_dim).to(self.device)
        enc_out, hidden = self.encoder(src)
        
        input = trg[:, 0]
        for t in range(1, trg_len):
            output, hidden = self.decoder(input, hidden, enc_out)
            outputs[:, t] = output
            
            teacher_force = random.random() < tf_ratio
            input = trg[:, t] if teacher_force else output.argmax(1)
        return outputs

# %% [markdown]
# ### 1.1.4 Calculate BELU
#  

# %%
def beam_search_decode(model, sentence_tokens, src_vocab, trg_vocab, device, beam_width=3, max_len=50):
    model.eval()
    
    src_indices = [1] + src_vocab.encode(sentence_tokens) + [2]
    src_tensor = torch.LongTensor(src_indices).unsqueeze(0).to(device)
    
    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src_tensor)

    beams = [(0.0, [trg_vocab.stoi["<SOS>"]], hidden)]
    
    for _ in range(max_len):
        new_beams = []
        finished_count = 0
        
        for score, seq, h in beams:
            if seq[-1] == trg_vocab.stoi["<EOS>"]:
                new_beams.append((score, seq, h))
                finished_count += 1
                continue
            
            input_tensor = torch.LongTensor([seq[-1]]).to(device)
            output, next_h = model.decoder(input_tensor, h, encoder_outputs)
            
            log_probs = F.log_softmax(output, dim=1)

            topk_probs, topk_idx = log_probs.topk(beam_width)
            
            for i in range(beam_width):
                new_score = score + topk_probs[0][i].item()
                new_seq = seq + [topk_idx[0][i].item()]
                new_beams.append((new_score, new_seq, next_h))
        
        beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]

        if finished_count == beam_width:
            break

    best_seq = beams[0][1]
    decoded_words = [trg_vocab.itos[idx] for idx in best_seq]
    
    return decoded_words


def evaluate_bleu(model, test_data, src_vocab, trg_vocab, device, beam_width=3):
    model.eval()
    total_bleu = 0
    smoother = SmoothingFunction().method1
    
    for src_toks, trg_toks in test_data:

        prediction = beam_search_decode(model, src_toks, src_vocab, trg_vocab, device, beam_width)
        

        pred_cleaned = [w for w in prediction if w not in ["<SOS>", "<EOS>", "<PAD>"]]
           
        score = sentence_bleu([trg_toks], pred_cleaned, smoothing_function=smoother)
        total_bleu += score
        
    avg_bleu = (total_bleu / len(test_data)) * 100
    return avg_bleu

# %% [markdown]
# ### 1.1.5 Training & evaluate

# %%
def train_one_epoch(model, loader, optimizer, criterion, tf_ratio):
    model.train()
    total_loss = 0
    for src, trg in loader:
        src, trg = src.to(model.device), trg.to(model.device)
        optimizer.zero_grad()
        output = model(src, trg, tf_ratio)
        
        loss = criterion(output[:, 1:].reshape(-1, output.shape[-1]), trg[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for src, trg in loader:
            src, trg = src.to(model.device), trg.to(model.device)
            output = model(src, trg, tf_ratio=0.0) # 评估时使用 Free Running
            loss = criterion(output[:, 1:].reshape(-1, output.shape[-1]), trg[:, 1:].reshape(-1))
            total_loss += loss.item()
    return total_loss / len(loader)


# %% [markdown]
# ### 1.1.5 main
# In this section we implements a complete training pipeline for a sequence-to-sequence (Seq2Seq) model. The process begins by setting key parameters such as batch size, embedding dimensions, and the number of training epochs, and checks for GPU availability to accelerate computation . It then loads and preprocesses the training, validation, and test datasets by tokenizing the text and building vocabulary tables (using the Vocabclass) that map words to numerical indices, filtering out low-frequency words to reduce noise . A custom collate_fnfunction is defined for the DataLoader to handle sequences of varying lengths by padding them with zeros and adding start (<SOS>) and end (<EOS>) tokens, ensuring batches are properly structured for the model . The model architecture consists of an encoder and a decoder (both based on RNNs like GRU or LSTM), combined into a Seq2Seq module that supports teacher forcing during training; however, here the teacher forcing ratio is set to 0, meaning the model relies entirely on its own predictions (free-running) at each step, which can improve robustness but may slow initial convergence . The training loop uses the Adam optimizer and cross-entropy loss (ignoring padding tokens) to update model parameters over multiple epochs, saving the best-performing model based on validation loss . Finally, the model is evaluated on the test set using loss and BLEU score metrics with different beam search widths (e.g., 1, 3, 5) to compare translation quality, where a higher BLEU score indicates better alignment with reference texts
# 

# %%


def main():
    #set initial parameters
    TRAIN_PATH = '../dataset/train_100k.jsonl'  
    VAL_PATH = '../dataset/valid.jsonl'
    TEST_PATH = '../dataset/test.jsonl'
    
    BATCH_SIZE = 128      
    EMB_DIM = 64          
    HID_DIM = 128          
    N_LAYERS = 2           
    DROPOUT = 0.2
    N_EPOCHS = 20          
    TF_RATIO = 1         # Teacher Forcing 
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {DEVICE}")

    # Read and preprocess data
    print("Loading and cleaning data...")
    
    train_src_tok, train_trg_tok = load_dataset(TRAIN_PATH)
    src_vocab = Vocab(train_src_tok, min_freq=2) 
    trg_vocab = Vocab(train_trg_tok, min_freq=2)
    
    # Read validation and test sets
    val_src_tok, val_trg_tok = load_dataset(VAL_PATH)
    test_src_tok, test_trg_tok = load_dataset(TEST_PATH)
    
    src_pretrain = get_word2vec_weights(src_vocab, train_src_tok, EMB_DIM)
    trg_pretrain = get_word2vec_weights(trg_vocab, train_trg_tok, EMB_DIM)

    print(f"Vocab size: Source={len(src_vocab)}, Target={len(trg_vocab)}")

    # DataLoader setup
    def collate_fn(batch):
        s_tensors = [torch.tensor([1] + src_vocab.encode(s) + [2]) for s, t in batch]
        t_tensors = [torch.tensor([1] + trg_vocab.encode(t) + [2]) for s, t in batch]
        return pad_sequence(s_tensors, batch_first=True, padding_value=0), \
               pad_sequence(t_tensors, batch_first=True, padding_value=0)

    train_loader = DataLoader(list(zip(train_src_tok, train_trg_tok)), 
                              BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    val_loader = DataLoader(list(zip(val_src_tok, val_trg_tok)), 
                            BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(list(zip(test_src_tok, test_trg_tok)), 
                             BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    # initialize model
    enc = Encoder(len(src_vocab), EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, pretrained_weights=src_pretrain).to(DEVICE)
    dec = Decoder(len(trg_vocab), EMB_DIM, HID_DIM, N_LAYERS, DROPOUT, pretrained_weights=trg_pretrain).to(DEVICE)
    model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    # Embedding randomly initialized and fine-tuned during training
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=0) # 忽略 <PAD>

    #training loop
    best_valid_loss = float('inf')
    
    print("Starting training...")
    for epoch in range(N_EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, TF_RATIO)
        
        valid_loss = evaluate(model, val_loader, criterion)
        
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(model.state_dict(), 'best_rnn_model.pt')
            print(f"Best model saved at Epoch {epoch+1}")
            
        print(f"Epoch {epoch+1:02} | Train Loss: {train_loss:.4f} | Val Loss: {valid_loss:.4f}")

    # final evaluation on test set
    print("\nFinal evaluation on Test Set...")
    model.load_state_dict(torch.load('best_rnn_model.pt'))
    test_loss = evaluate(model, test_loader, criterion)
    print(f"Test Loss: {test_loss:.4f}")

    print("Final Evaluation Results:")
    model.load_state_dict(torch.load('best_rnn_model.pt'))

    # comparison of Greedy (Beam=1) and Beam Search (Beam=3/5)
    for k in [1, 3, 5]:
        bleu_score = evaluate_bleu(model, list(zip(test_src_tok, test_trg_tok)), 
                                  src_vocab, trg_vocab, DEVICE, beam_width=k)
        print(f"Beam Width {k} | BLEU Score: {bleu_score:.2f}")

# %%
if __name__ == "__main__":
    main()


