#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试脚本：加载训练好的模型，在测试集上计算 BLEU 指标，并展示翻译示例
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from datasets import load_dataset, load_metric
from collections import Counter
import spacy
import math
import argparse
import os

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

@torch.no_grad()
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

def ids_to_text(ids_tensor, vocab):
    sentences = []
    for id_seq in ids_tensor:
        words = []
        for token_id_tensor in id_seq:
            token_id = token_id_tensor.item()
            if token_id == EOS_IDX:
                break
            if token_id == PAD_IDX:
                continue
            if token_id in [SOS_IDX, UNK_IDX]:
                continue
            words.append(vocab.idx_to_word[token_id])
        sentences.append(" ".join(words))
    return sentences

def evaluate_and_show_examples(model, test_loader, device, bleu_metric, vocab_tgt, 
                                tokenize_en, dataset_test, num_examples=5):
    """
    在测试集上计算 BLEU 并展示翻译示例
    """
    model.eval()
    all_hypotheses = []
    all_references = []
    
    # 用于展示的示例
    example_src_texts = []
    example_hyp_texts = []
    example_ref_texts = []
    example_count = 0
   
    with torch.no_grad():
        for batch_idx, (src, tgt) in enumerate(test_loader):
            src, tgt = src.to(device), tgt.to(device)
            tgt_labels = tgt[:, 1:]
            src_mask = Transformer.create_src_mask(src, PAD_IDX)
           
            # 生成翻译
            generated_ids = greedy_decode(model, src, src_mask,
                                          max_len=tgt.size(1) + 10,
                                          sos_idx=SOS_IDX,
                                          eos_idx=EOS_IDX,
                                          device=device)
           
            hypotheses = ids_to_text(generated_ids[:, 1:], vocab_tgt)
            references = ids_to_text(tgt_labels, vocab_tgt)
           
            all_hypotheses.extend(hypotheses)
            all_references.extend([[r] for r in references])
            
            # 收集示例用于展示
            if example_count < num_examples:
                batch_size = src.size(0)
                for i in range(min(batch_size, num_examples - example_count)):
                    # 获取原始英文文本
                    dataset_idx = batch_idx * test_loader.batch_size + i
                    if dataset_idx < len(dataset_test):
                        src_text = dataset_test[dataset_idx]['translation']['en']
                        example_src_texts.append(src_text)
                        example_hyp_texts.append(hypotheses[i])
                        example_ref_texts.append(references[i])
                        example_count += 1
                        if example_count >= num_examples:
                            break

    # 计算 BLEU
    bleu_score = 0.0
    if all_hypotheses:
        bleu_result = bleu_metric.compute(predictions=all_hypotheses, references=all_references)
        bleu_score = bleu_result['score']
   
    return bleu_score, example_src_texts, example_hyp_texts, example_ref_texts

def main():
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "3" 
    parser = argparse.ArgumentParser(description='测试 Transformer 模型并计算 BLEU 指标')
    parser.add_argument('--checkpoint', type=str, default="results/Rope/transformer_model_best_bleu.pt", help='模型权重路径')
    parser.add_argument('--batch_size', type=int, default=32, help='测试批大小')
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--h', type=int, default=4)
    parser.add_argument('--d_ff', type=int, default=512)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--use_rope', action='store_true', help='使用 RoPE')
    parser.add_argument('--disable_positional_encoding', action='store_true', help='禁用位置编码')
    parser.add_argument('--num_examples', type=int, default=10, help='展示的翻译示例数量')
    parser.add_argument('--save_results', type=str, default='test_results.txt', help='保存结果的文件路径')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # 加载数据集
    print('正在加载 IWSLT2017 (en-de) 数据集...')
    dataset = load_dataset('iwslt2017', 'iwslt2017-en-de')
    tokenize_en, tokenize_de = load_tokenizers()

    # 构建词表（使用训练集）
    vocab_src = build_vocabulary(dataset, tokenize_en, 'en')
    vocab_tgt = build_vocabulary(dataset, tokenize_de, 'de')

    def transform_sample(sample):
        src_ids = text_transform(vocab_src, tokenize_en, sample['translation']['en'])
        tgt_ids = text_transform(vocab_tgt, tokenize_de, sample['translation']['de'])
        return {"src_ids": src_ids, "tgt_ids": tgt_ids}

    collate_fn = get_collate_fn(PAD_IDX)
    
    # 使用测试集
    if 'test' in dataset:
        test_data = dataset['test']
        print(f"测试集大小: {len(test_data)}")
    else:
        print("数据集中无 test split，使用 validation 代替")
        test_data = dataset['validation']
        print(f"验证集大小: {len(test_data)}")
    
    test_data_transformed = test_data.map(transform_sample, remove_columns=['translation'])
    test_loader = DataLoader(test_data_transformed, batch_size=args.batch_size, 
                            shuffle=False, collate_fn=collate_fn)

    src_vocab_size = len(vocab_src)
    tgt_vocab_size = len(vocab_tgt)

    print(f'源词表大小: {src_vocab_size}, 目标词表大小: {tgt_vocab_size}')
    print(f'use_rope={args.use_rope}, disable_positional_encoding={args.disable_positional_encoding}')

    # 构建模型
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=args.d_model,
        h=args.h,
        d_ff=args.d_ff,
        dropout=args.dropout,
        num_layers=args.num_layers,
        use_rope=args.use_rope,
        disable_positional_encoding=args.disable_positional_encoding
    ).to(device)

    # 加载权重
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f'未找到模型权重: {args.checkpoint}')
    print(f'加载权重: {args.checkpoint}')
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)

    # 加载 BLEU 评估器
    bleu_metric = load_metric('sacrebleu')

    print('\n开始测试...')
    bleu_score, src_texts, hyp_texts, ref_texts = evaluate_and_show_examples(
        model, test_loader, device, bleu_metric, vocab_tgt, 
        tokenize_en, test_data, num_examples=args.num_examples
    )

    # 打印结果
    print(f'\n{"="*80}')
    print(f'测试集 BLEU 分数: {bleu_score:.2f}')
    print(f'{"="*80}\n')

    print(f'以下是 {len(src_texts)} 个翻译示例:\n')
    
    results_lines = []
    results_lines.append(f'测试集 BLEU 分数: {bleu_score:.2f}\n')
    results_lines.append('='*80 + '\n')
    
    for i, (src, hyp, ref) in enumerate(zip(src_texts, hyp_texts, ref_texts), 1):
        example_text = f'示例 {i}:\n'
        example_text += f'  [英文原文 (EN)]: {src}\n'
        example_text += f'  [模型生成 (DE)]: {hyp}\n'
        example_text += f'  [参考答案 (DE)]: {ref}\n'
        example_text += '-'*80 + '\n'
        
        print(example_text)
        results_lines.append(example_text)

    # 保存结果到文件
    with open(args.save_results, 'w', encoding='utf-8') as f:
        f.writelines(results_lines)
    
    print(f'\n结果已保存到: {args.save_results}')

if __name__ == '__main__':
    main()
