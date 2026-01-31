import os
import glob
import re
import torch
from torch.utils.data import Dataset
from transformers import RobertaTokenizer
from ast_parser import PHPASTParser

def code_pre(outstring):
    """
    Simple PHP code preprocessing to remove comments and normalize whitespace.
    """
    try:
        # Remove /* ... */ comments
        outstring = re.sub(r'/\*.*?\*/', '', outstring, flags=re.S)
        # Remove // comments
        outstring = re.sub(r'//.*', '', outstring)
        # Remove # comments
        outstring = re.sub(r'#.*', ' ', outstring)
        # Normalize newlines
        outstring = re.sub(r'[\r\n]+', ' ', outstring)
        # Normalize multiple spaces
        outstring = re.sub(r'\s+', ' ', outstring)
    except:
        pass
    return outstring.strip()

def compress_code(code, threshold=200):
    """
    Semantic compression for Source View.
    Replaces long string literals with <LONG_STR>.
    """
    def replace_long_str(match):
        s = match.group(0)
        if len(s) > threshold:
            return '"<LONG_STR>"'
        return s
    
    try:
        # Regex for single and double quoted strings (handling escaped quotes)
        pattern = r"'[^'\\]*(?:\\.[^'\\]*)*'|\"[^\"\\]*(?:\\.[^\"\\]*)*\""
        code = re.sub(pattern, replace_long_str, code)
    except:
        pass
    return code

def list_php_files(dir_path):
    patterns = ["**/*.php", "**/*.PHP", "**/*.Php", "**/*.pHp"]
    files = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(dir_path, p), recursive=True))
    return sorted(list(set(files)))

class MultiViewDataset(Dataset):
    def __init__(self, root_dir, max_length=512, ast_max_length=128, mode='train'):
        self.root_dir = root_dir
        self.max_length = max_length
        self.ast_max_length = ast_max_length
        self.mode = mode
        
        # Load samples
        # Assuming structure: root_dir/black and root_dir/white
        black_dir = os.path.join(root_dir, "black")
        white_dir = os.path.join(root_dir, "white")
        
        self.samples = []
        if os.path.exists(black_dir):
            for f in list_php_files(black_dir):
                self.samples.append((f, 1))
        if os.path.exists(white_dir):
            for f in list_php_files(white_dir):
                self.samples.append((f, 0))
                
        if not self.samples:
            # Fallback for flat structure or other structures if needed, 
            # but user specified minidata structure which has black/white.
            pass

        # Initialize Tokenizer
        # Use local cache if possible to avoid download
        cache_dir = "xxx"
        if not os.path.exists(cache_dir):
            cache_dir = "./models/codebert-base"
        
        try:
            self.tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base", cache_dir=cache_dir)
        except:
            self.tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")
            
        # Initialize AST Parser
        self.ast_parser = PHPASTParser()
        self.vocab_size = self.ast_parser.get_vocab_size()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, label = self.samples[idx]
        
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                code = f.read()
        except:
            code = ""

        # 1. Source View (CodeBERT)
        clean_code = code_pre(code)
        # Semantic Compression
        compressed_code = compress_code(clean_code)
        
        # Tokenize
        # We need to handle truncation manually to support head+tail strategy
        tokens = self.tokenizer.tokenize(compressed_code)
        
        # Smart Truncation (Head + Tail)
        max_seq_length = self.max_length - 2 # Account for [CLS] and [SEP]
        if len(tokens) > max_seq_length:
            head_len = max_seq_length // 2
            tail_len = max_seq_length - head_len
            tokens = tokens[:head_len] + tokens[-tail_len:]
            
        # Convert to ids and add special tokens
        input_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        input_ids = [self.tokenizer.cls_token_id] + input_ids + [self.tokenizer.sep_token_id]
        
        # Padding
        padding_length = self.max_length - len(input_ids)
        if padding_length > 0:
            input_ids = input_ids + [self.tokenizer.pad_token_id] * padding_length
            mask = [1] * (len(input_ids) - padding_length) + [0] * padding_length
        else:
            mask = [1] * len(input_ids)
            
        # 2. AST View
        ast_ids = self.ast_parser.parse(code, max_length=self.ast_max_length)
        
        # 3. Stats View
        stats = self.ast_parser.get_stats(code)
        
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "ast_ids": torch.tensor(ast_ids, dtype=torch.long),
            "stats": torch.tensor(stats, dtype=torch.float),
            "label": torch.tensor(label, dtype=torch.long)
        }
