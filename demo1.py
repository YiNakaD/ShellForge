import os
import glob
import argparse
import time
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer
from colorama import init, Fore, Style

# Import local modules
from dataset import code_pre
from ast_parser import PHPASTParser
from model import MultiViewWebshellModel
from utils import get_device

# Initialize colorama
init(autoreset=True)

def list_php_files(root: str):
    pats = ["**/*.php", "**/*.PHP", "**/*.Php", "**/*.pHp"]
    files = []
    for p in pats:
        files.extend(glob.glob(os.path.join(root, p), recursive=True))
    return sorted(set(files))

class InferDataset(Dataset):
    def __init__(self, file_list, max_length=512, ast_max_length=128):
        self.files = file_list
        self.max_length = max_length
        self.ast_max_length = ast_max_length
        
        # Initialize Tokenizer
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
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                code = f.read()
        except:
            code = ""
            
        # 1. Source View
        clean_code = code_pre(code)[:10000]
        inputs = self.tokenizer.encode_plus(
            clean_code,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_token_type_ids=True,
        )
        
        # 2. AST View
        ast_ids = self.ast_parser.parse(code, max_length=self.ast_max_length)
        
        # 3. Stats View
        stats = self.ast_parser.get_stats(code)
        
        return {
            "input_ids": torch.tensor(inputs["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(inputs["attention_mask"], dtype=torch.long),
            "ast_ids": torch.tensor(ast_ids, dtype=torch.long),
            "stats": torch.tensor(stats, dtype=torch.float),
            "path": path,
        }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan_dir", type=str, default="xxx",
                        help="directory to scan .php recursively")
    parser.add_argument("--ckpt", type=str, default="./model/best_model.pth",
                        help="checkpoint path")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--ast_max_length", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    
    args = parser.parse_args()
    
    device = get_device()
    files = list_php_files(args.scan_dir)
    if not files:
        print(f"No .php files under: {args.scan_dir}")
        return

    print(f"Scanning {len(files)} files in {args.scan_dir}...")

    # Dataset & DataLoader
    ds = InferDataset(files, max_length=args.max_length, ast_max_length=args.ast_max_length)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers) # pin_memory caused issues on some win envs if cpu

    # Model
    # Need to instantiate model with correct vocab size
    # We can get it from the dataset instance
    model = MultiViewWebshellModel(ast_vocab_size=ds.vocab_size)
    model.to(device)
    
    # Load Checkpoint
    if os.path.exists(args.ckpt):
        print(f"Loading checkpoint: {args.ckpt}")
        try:
            state = torch.load(args.ckpt, map_location=device)
            model.load_state_dict(state)
        except Exception as e:
            print(f"{Fore.RED}Error loading checkpoint: {e}{Style.RESET_ALL}")
            # Try loading partial keys if needed, or fail
            return
    else:
        # Fallback to generic best_model.pth if specified one missing
        fallback = os.path.join(os.path.dirname(args.ckpt), "best_model.pth")
        if os.path.exists(fallback):
             print(f"{Fore.YELLOW}Warning: {args.ckpt} not found. Loading {fallback} instead.{Style.RESET_ALL}")
             state = torch.load(fallback, map_location=device)
             model.load_state_dict(state)
        else:
            print(f"{Fore.RED}Checkpoint not found: {args.ckpt}{Style.RESET_ALL}")
            return

    model.eval()
    
    t0 = time.time()
    total_files = 0
    webshell_count = 0
    
    print("-" * 80)
    print(f"{'File':<60} | {'Type':<10} | {'Conf':<6}")
    print("-" * 80)

    with torch.no_grad():
        for batch in dl:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            ast_ids = batch["ast_ids"].to(device)
            stats = batch["stats"].to(device)
            paths = batch["path"]
            
            logits = model(input_ids, attention_mask, ast_ids, stats)
            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            
            for i in range(len(paths)):
                path = paths[i]
                pred = preds[i].item()
                prob = probs[i]
                confidence = prob[pred].item()
                
                filename = os.path.basename(path)
                # Truncate path for display if too long
                display_path = path if len(path) < 60 else "..." + path[-57:]
                
                if pred == 1: # Webshell
                    tag = "WEBSHELL"
                    color = Fore.RED
                    webshell_count += 1
                else: # Normal
                    tag = "NORMAL"
                    color = Fore.GREEN
                
                print(f"{color}{display_path:<60} | {tag:<10} | {confidence:.4f}{Style.RESET_ALL}")
                total_files += 1

    dt = time.time() - t0
    print("-" * 80)
    print(f"Scan Finished.")
    print(f"Total Files: {total_files}")
    print(f"{Fore.RED}Webshells Found: {webshell_count}{Style.RESET_ALL}")
    print(f"{Fore.GREEN}Normal Files: {total_files - webshell_count}{Style.RESET_ALL}")
    print(f"Time Elapsed: {dt:.2f}s")

if __name__ == "__main__":
    main()
