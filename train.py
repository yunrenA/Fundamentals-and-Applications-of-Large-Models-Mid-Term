import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR

from datasets import load_dataset
from collections import Counter
import spacy

import math
import copy
import time
import os
from datasets import load_metric
from src.model.transformer import Transformer

UNK_IDX, PAD_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3
special_symbols = ['<unk>', '<pad>', '<sos>', '<eos>']

class Vocab:

    def __init__(self, counter, specials, min_freq):

        self.word_to_idx = {}
        self.idx_to_word = []

        for i, symbol in enumerate(specials):
            self.word_to_idx[symbol] = i
            self.idx_to_word.append(symbol)

        self.unk_idx = self.word_to_idx['<unk>']


        for word, freq in counter.items():
            if freq >= min_freq:
                if word not in self.word_to_idx:
                    idx = len(self.idx_to_word)
                    self.word_to_idx[word] = idx
                    self.idx_to_word.append(word)


    def __len__(self):

        return len(self.idx_to_word)

    def __getitem__(self, token):

        return self.word_to_idx.get(token, self.unk_idx)

    def set_default_index(self, idx):

        self.unk_idx = idx

def load_tokenizers():

    print("正在加载 Spacy 分词器 (EN & DE)...")
    try:

        spacy_en = spacy.load('en_core_web_sm')
        spacy_de = spacy.load('de_core_news_sm')

    except IOError:
        print("请先运行: python -m spacy download en_core_web_sm")
        print("和: python -m spacy download de_core_news_sm")
        exit()   

    def tokenize_en(text):
        return [tok.text for tok in spacy_en.tokenizer(text)]

    def tokenize_de(text):
        return [tok.text for tok in spacy_de.tokenizer(text)]

    return tokenize_en, tokenize_de

def build_vocabulary(dataset, tokenizer, lang):

    print(f"正在为 {lang} 构建词表...")
    counter = Counter()
    for data_sample in dataset['train']:
        counter.update(tokenizer(data_sample['translation'][lang]))

    vocab = Vocab(counter, specials=special_symbols, min_freq=2)
    vocab.set_default_index(UNK_IDX)
    return vocab

def text_transform(vocab, tokenizer, text):
    tokens = tokenizer(text)
    return [SOS_IDX] + [vocab[token] for token in tokens] + [EOS_IDX]

def get_collate_fn(pad_idx):

    def collate_fn(batch):

        src_batch, tgt_batch = [], []
        for sample in batch:

            src_batch.append(torch.tensor(sample["src_ids"], dtype=torch.long))
            tgt_batch.append(torch.tensor(sample["tgt_ids"], dtype=torch.long))

        src_batch_padded = pad_sequence(src_batch, batch_first=True, padding_value=pad_idx)
        tgt_batch_padded = pad_sequence(tgt_batch, batch_first=True, padding_value=pad_idx)

        return src_batch_padded, tgt_batch_padded
    
    return collate_fn

def get_dataloaders(batch_size):

    print("正在加载 IWSLT2017 (en-de) 数据集...")
    dataset = load_dataset('iwslt2017', 'iwslt2017-en-de')
    tokenize_en, tokenize_de = load_tokenizers()

    vocab_src = build_vocabulary(dataset, tokenize_en, 'en')
    vocab_tgt = build_vocabulary(dataset, tokenize_de, 'de')

    SRC_VOCAB_SIZE = len(vocab_src)
    TGT_VOCAB_SIZE = len(vocab_tgt)

    print(f"源 (EN) 词表大小: {SRC_VOCAB_SIZE}")
    print(f"目标 (DE) 词表大小: {TGT_VOCAB_SIZE}")
    print(f"PAD_IDX: {PAD_IDX}")

    def transform_sample(sample):

            src_ids = text_transform(vocab_src, tokenize_en, sample['translation']['en'])
            tgt_ids = text_transform(vocab_tgt, tokenize_de, sample['translation']['de'])
            return {"src_ids": src_ids, "tgt_ids": tgt_ids}

    collate_fn = get_collate_fn(PAD_IDX)

    train_data = dataset['train'].map(transform_sample, remove_columns=['translation'])
    val_data = dataset['validation'].map(transform_sample, remove_columns=['translation'])

    train_dataloader = DataLoader(train_data, batch_size=batch_size,
                                  shuffle=True, collate_fn=collate_fn)

    val_dataloader = DataLoader(val_data, batch_size=batch_size,
                                shuffle=False, collate_fn=collate_fn)

    return train_dataloader, val_dataloader, vocab_src, vocab_tgt, PAD_IDX



def train_epoch(model, optimizer, scheduler, criterion, train_loader, device, grad_clip):

    model.train()
    total_loss = 0
    start_time = time.time()

    for i, (src, tgt) in enumerate(train_loader):

        src, tgt = src.to(device), tgt.to(device)      
        tgt_input = tgt[:, :-1]
        tgt_labels = tgt[:, 1:]

        src_mask = Transformer.create_src_mask(src, PAD_IDX)
        tgt_mask = Transformer.create_tgt_mask(tgt_input, PAD_IDX)

        optimizer.zero_grad()

        logits = model(src, tgt_input, src_mask, tgt_mask)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_labels.reshape(-1))


        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step() 
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    elapsed = time.time() - start_time
    print(f"  [训练] Epoch 平均损失: {avg_loss:.4f}, 耗时: {elapsed:.2f}s")
    return avg_loss

def greedy_decode(model, src, src_mask, max_len, sos_idx, eos_idx, device):
    model.eval()
    src_embedded = model.src_embed(src) * math.sqrt(model.d_model)
    if model.pos_enc is not None:
        src_embedded = model.pos_enc(src_embedded)
    memory = model.encoder(src_embedded, src_mask)
    ys = torch.ones(src.size(0), 1).fill_(sos_idx).type_as(src).to(device)

    for i in range(max_len - 1):
        tgt_len = ys.size(1)
        tgt_mask = torch.tril(torch.ones((tgt_len, tgt_len), device=device)).bool()
        tgt_embedded = model.tgt_embed(ys) * math.sqrt(model.d_model)
        if model.pos_enc is not None:
            tgt_embedded = model.pos_enc(tgt_embedded)
        out = model.decoder(tgt_embedded, memory, src_mask, tgt_mask)
        prob = model.generator(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        ys = torch.cat([ys, next_word.unsqueeze(1)], dim=1)

    return ys



def convert_ids_to_text(ids_tensor, vocab, pad_idx, eos_idx):


    sentences = []
    for id_seq in ids_tensor:
        words = []
        for token_id_tensor in id_seq:

            token_id = token_id_tensor.item()

            if token_id == eos_idx:
                break  # 序列结束

            if token_id == pad_idx:
                continue # 跳过 padding

            if token_id in [SOS_IDX, UNK_IDX, PAD_IDX, EOS_IDX]:
                continue # 跳过其他特殊标记
       
            words.append(vocab.idx_to_word[token_id])
        sentences.append(" ".join(words))
    return sentences

def evaluate(model, criterion, val_loader, device, bleu_metric, vocab_tgt, pad_idx, sos_idx, eos_idx):

    model.eval()
    total_loss = 0
    all_hypotheses = []
    all_references = []

    with torch.no_grad():

        for src, tgt in val_loader:

            src, tgt = src.to(device), tgt.to(device)
            tgt_input = tgt[:, :-1]
            tgt_labels = tgt[:, 1:]
            src_mask = Transformer.create_src_mask(src, pad_idx)
            tgt_mask = Transformer.create_tgt_mask(tgt_input, pad_idx)         
            logits = model(src, tgt_input, src_mask, tgt_mask)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_labels.reshape(-1))
            total_loss += loss.item()
            src_mask_for_gen = Transformer.create_src_mask(src, pad_idx)
            generated_ids = greedy_decode(model, src, src_mask_for_gen,
                                          max_len=tgt.size(1) + 10, 
                                          sos_idx=sos_idx,
                                          eos_idx=eos_idx,
                                          device=device)

            hypotheses = convert_ids_to_text(generated_ids[:, 1:], vocab_tgt, pad_idx, eos_idx)
            references = convert_ids_to_text(tgt_labels, vocab_tgt, pad_idx, eos_idx)
            all_hypotheses.extend(hypotheses)
            all_references.extend([[r] for r in references])


    avg_loss = total_loss / len(val_loader)
    perplexity = math.exp(avg_loss)
    bleu_score = 0.0

    if all_hypotheses:
        bleu_result = bleu_metric.compute(predictions=all_hypotheses, references=all_references)
        bleu_score = bleu_result['score']

    print(f"  [验证] Epoch 平均损失: {avg_loss:.4f}, 困惑度(PPL): {perplexity:.4f}, BLEU: {bleu_score:.2f}")

    return avg_loss, perplexity, bleu_score

def main():

    config = {
        "d_model": 128,        
        "h": 4,                
        "d_ff": 512,            
        "num_layers": 2,        
        "dropout": 0.1,        
        "batch_size": 64,
        "lr": 3e-4,            
        "num_epochs": 30,       # 训练轮数
        "grad_clip": 1.0,       # 梯度裁剪值
        "model_save_path": "./transformer_model.pt" # 模型保存路径
    }

    SEED = 1234
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    train_loader, val_loader, vocab_src, vocab_tgt, pad_idx = get_dataloaders(config["batch_size"])

    global PAD_IDX
    PAD_IDX = pad_idx

    SRC_VOCAB_SIZE = len(vocab_src)

    TGT_VOCAB_SIZE = len(vocab_tgt)
    model = Transformer(
        src_vocab_size=SRC_VOCAB_SIZE,
        tgt_vocab_size=TGT_VOCAB_SIZE,
        d_model=config["d_model"],
        h=config["h"],
        d_ff=config["d_ff"],
        dropout=config["dropout"],
        num_layers=config["num_layers"],
        use_rope=True
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])

    warmup_steps = 2000 

   
    def lr_lambda(step):

        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        else:
            return 1.0
        
    scheduler = LambdaLR(optimizer, lr_lambda)
    bleu_metric = load_metric('sacrebleu')

    print("\n--- 开始训练 ---")

    train_losses, val_losses, bleu_scores, ppl_scores = [], [], [], []
    top_5_checkpoints = []

    for epoch in range(1, config["num_epochs"] + 1):

        print(f"\n--- Epoch {epoch}/{config['num_epochs']} ---")

        train_loss = train_epoch(
                    model, optimizer, scheduler, criterion, train_loader, device,
                    config["grad_clip"]
                )

        val_loss, ppl, bleu = evaluate(
            model, criterion, val_loader, device,
            bleu_metric, vocab_tgt,
            PAD_IDX, SOS_IDX, EOS_IDX
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        bleu_scores.append(bleu)
        ppl_scores.append(ppl)


        is_top_5 = False
        if len(top_5_checkpoints) < 5:
            is_top_5 = True
        elif bleu > top_5_checkpoints[0][0]: # [0][0] 是最低的 BLEU 分
            is_top_5 = True

        if is_top_5:

            checkpoint_path = f"results/model_epoch_{epoch}_bleu_{bleu:.2f}.pt"

            torch.save(model.state_dict(), checkpoint_path)
            print(f"  [保存] New top-5 model saved: {checkpoint_path}")

            top_5_checkpoints.append((bleu, epoch, checkpoint_path))
            top_5_checkpoints.sort(key=lambda x: x[0])

            if len(top_5_checkpoints) > 5:
                worst_checkpoint = top_5_checkpoints.pop(0) # 移除第一个 (最低分)
                worst_path = worst_checkpoint[2]
                if os.path.exists(worst_path):
                    os.remove(worst_path)
                    print(f"  [删除] Removed old top-5 checkpoint: {worst_path}")

    final_model_path = config["model_save_path"].replace(".pt", "_final_epoch.pt")
    torch.save(model.state_dict(), final_model_path)
    print(f"\n训练完成。最后一个 Epoch 的模型已保存到 {final_model_path}")

    if top_5_checkpoints:

        import shutil
        best_model_path = top_5_checkpoints[-1][2] # 列表已排序, 最后一个是最高分
        best_model_save_path = config["model_save_path"].replace(".pt", "_best_bleu.pt")
        shutil.copyfile(best_model_path, best_model_save_path)
        print(f"最佳 (Top-1) BLEU 模型已复制到: {best_model_save_path}")

    else:
        print("未能在训练中保存任何 Top-5 模型。")

    print("\n--- Top 5 Checkpoints ---")
    for (bleu, epoch, path) in sorted(top_5_checkpoints, key=lambda x: x[0], reverse=True):
        print(f"  Epoch {epoch}: BLEU = {bleu:.2f}, Path = {path}")

    try:

        import matplotlib.pyplot as plt

        plt.figure()
        plt.plot(train_losses, label='Train Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('Training and Validation Loss')
        plt.savefig('results/loss_curve.png')
        print("损失曲线图已保存到 results/loss_curve.png")

        # 图 2: 绘制 BLEU
        plt.figure()
        plt.plot(bleu_scores, label='BLEU Score', color='green')
        plt.xlabel('Epoch')
        plt.ylabel('BLEU Score')
        plt.legend()
        plt.title('Validation BLEU Score')
        plt.savefig('results/bleu_curve.png')
        print("BLEU 曲线图已保存到 results/bleu_curve.png")

        plt.figure()
        plt.plot(ppl_scores, label='Validation PPL', color='orange')
        plt.xlabel('Epoch')
        plt.ylabel('Perplexity (PPL)')
        plt.legend()
        plt.title('Validation Perplexity')
        plt.savefig('results/ppl_curve.png')
        print("PPL 曲线图已保存到 results/ppl_curve.png")

    except ImportError:
        print("未安装 matplotlib。跳过绘图。")
        print(f"Train losses: {train_losses}")
        print(f"Val losses: {val_losses}")
        print(f"BLEU scores: {bleu_scores}")
        print(f"PPL scores: {ppl_scores}") # <-- [新] 打印 PPL


if __name__ == "__main__":
    
    os.makedirs("results", exist_ok=True)

    main()