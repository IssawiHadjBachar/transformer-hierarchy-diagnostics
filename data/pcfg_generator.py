import random
import torch
from torch.utils.data import Dataset

GRAMMAR = {
    "S": [["Det", "Noun", "Verb"]],
    "Det": [["the"], ["a"]],
    "Noun": [["cat"], ["dog"]],
    "Verb": [["chased"], ["ate"]]
}

def generate_sentence(symbol="S"):
    if symbol not in GRAMMAR:
        return [symbol]
    derivation = random.choice(GRAMMAR[symbol])
    sentence = []
    for sym in derivation:
        sentence.extend(generate_sentence(sym))
    return sentence

class PCFGDataset(Dataset):
    def __init__(self, num_samples=2000):
        self.vocab = ["<pad>", "the", "a", "cat", "dog", "chased", "ate"]
        self.word2idx = {word: i for i, word in enumerate(self.vocab)}
        raw_sentences = [generate_sentence() for _ in range(num_samples)]
        tokenized_data = [[self.word2idx[w] for w in sent] for sent in raw_sentences]
        self.data = torch.tensor(tokenized_data, dtype=torch.long)
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        return self.data[idx, :-1], self.data[idx, 1:]
