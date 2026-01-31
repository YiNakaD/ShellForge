import os
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn import metrics
import wandb
from tqdm import tqdm
import warnings

# Suppress huggingface warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub")

from dataset import MultiViewDataset
from model import MultiViewWebshellModel
from utils import set_seed, setup_logger, get_device

logger = setup_logger()

def train_one_epoch(model, loader, optimizer, criterion, device, use_wandb=False, epoch=1):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_cnt = 0
    y_true = []
    y_pred = []
    
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)
    for batch_idx, batch in enumerate(pbar):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        ast_ids = batch["ast_ids"].to(device)
        stats = batch["stats"].to(device)
        labels = batch["label"].to(device)
        
        optimizer.zero_grad()
        
        logits = model(input_ids, attention_mask, ast_ids, stats)
        loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct = (preds == labels).sum().item()
        total_correct += correct
        cnt = labels.size(0)
        total_cnt += cnt
        
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
        
        pbar.set_postfix({"loss": loss.item(), "acc": total_correct/total_cnt})
        
        if use_wandb and batch_idx % 10 == 0:
            batch_acc = correct / cnt
            wandb.log({
                "train/batch_loss": loss.item(),
                "train/batch_acc": batch_acc,
                "train/epoch": epoch,
                "train/batch": batch_idx + (epoch - 1) * len(loader)
            })
            
    avg_loss = total_loss / total_cnt
    avg_acc = total_correct / total_cnt
    
    # Metrics
    precision = metrics.precision_score(y_true, y_pred, average='binary', zero_division=0)
    recall = metrics.recall_score(y_true, y_pred, average='binary', zero_division=0)
    f1 = metrics.f1_score(y_true, y_pred, average='binary', zero_division=0)
    
    return avg_loss, avg_acc, f1, precision, recall

@torch.no_grad()
def evaluate(model, loader, criterion, device, use_wandb=False, epoch=None, split="val"):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_cnt = 0
    y_true = []
    y_pred = []
    
    for batch_idx, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        ast_ids = batch["ast_ids"].to(device)
        stats = batch["stats"].to(device)
        labels = batch["label"].to(device)
        
        logits = model(input_ids, attention_mask, ast_ids, stats)
        loss = criterion(logits, labels)
        
        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_cnt += labels.size(0)
        
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
        
        if use_wandb and split == "val" and batch_idx % 10 == 0:
            batch_acc = (preds == labels).float().mean().item()
            wandb.log({
                f"{split}/batch_loss": loss.item(),
                f"{split}/batch_acc": batch_acc,
                f"{split}/epoch": epoch,
                f"{split}/batch": batch_idx + (epoch - 1) * len(loader) if epoch else batch_idx
            })

    avg_loss = total_loss / total_cnt
    avg_acc = total_correct / total_cnt
    
    # Metrics
    precision = metrics.precision_score(y_true, y_pred, average='binary', zero_division=0)
    recall = metrics.recall_score(y_true, y_pred, average='binary', zero_division=0)
    f1 = metrics.f1_score(y_true, y_pred, average='binary', zero_division=0)
    
    return avg_loss, avg_acc, f1, precision, recall

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="xxx")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_dir", type=str, default="./model")
    parser.add_argument("--use_wandb", action="store_true")
    
    args = parser.parse_args()
    
    set_seed(args.seed)
    os.makedirs(args.model_dir, exist_ok=True)
    device = get_device()
    
    # 1. Dataset
    full_dataset = MultiViewDataset(root_dir=args.data_root)
    indices = list(range(len(full_dataset)))
    labels = [sample[1] for sample in full_dataset.samples]
    
    # Stratified Split (80/10/10)
    train_idx, temp_idx = train_test_split(
        indices, 
        test_size=0.2, 
        stratify=labels, 
        random_state=args.seed
    )
    temp_labels = [labels[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, 
        test_size=0.5, 
        stratify=temp_labels, 
        random_state=args.seed
    )
    
    train_dataset = Subset(full_dataset, train_idx)
    val_dataset = Subset(full_dataset, val_idx)
    test_dataset = Subset(full_dataset, test_idx)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Distribution Info
    def get_dist(idxs):
        ys = [labels[i] for i in idxs]
        u, c = np.unique(ys, return_counts=True)
        return dict(zip(u.tolist(), c.tolist()))
        
    print(f"Loaded {len(train_idx)} samples for train split")
    print(f"Loaded {len(val_idx)} samples for val split")
    print(f"Loaded {len(test_idx)} samples for test split")
    
    print(f"Label distribution - Train: {get_dist(train_idx)}")
    print(f"Label distribution - Val: {get_dist(val_idx)}")
    print(f"Label distribution - Test: {get_dist(test_idx)}")
    
    print(f"Data loaded - Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    
    # 2. Model
    model = MultiViewWebshellModel(ast_vocab_size=full_dataset.vocab_size)
    model.to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    
    # WandB
    if args.use_wandb:
        wandb.init(project="webshell_multiview_v2", config=args)
        wandb.watch(model)
        
    # 3. Training Loop
    best_acc = 0.0
    start_total_time = time.time()
    
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, tr_f1, tr_precision, tr_recall = train_one_epoch(
            model, train_loader, optimizer, criterion, device, 
            use_wandb=args.use_wandb, epoch=epoch
        )
        
        va_loss, va_acc, va_f1, va_precision, va_recall = evaluate(
            model, val_loader, criterion, device, 
            use_wandb=args.use_wandb, epoch=epoch, split="val"
        )
        
        print(f"[Epoch {epoch:02d}] "
              f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"f1={tr_f1:.4f} precision={tr_precision:.4f} recall={tr_recall:.4f} | "
              f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} "
              f"f1={va_f1:.4f} precision={va_precision:.4f} recall={va_recall:.4f}")
        
        if args.use_wandb:
            wandb.log({
                "epoch": epoch,
                "train/epoch_loss": tr_loss,
                "train/epoch_acc": tr_acc,
                "train/f1": tr_f1,
                "train/precision": tr_precision,
                "train/recall": tr_recall,
                "val/loss": va_loss,
                "val/acc": va_acc,
                "val/f1": va_f1,
                "val/precision": va_precision,
                "val/recall": va_recall,
            })
            
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), os.path.join(args.model_dir, "best_model.pth"))
            logger.info(f"New best model saved with Acc: {best_acc:.4f}")
            
    # Final Test
    te_loss, te_acc, te_f1, te_precision, te_recall = evaluate(
        model, test_loader, criterion, device, 
        use_wandb=args.use_wandb, split="test"
    )
    print(f"[Test] loss={te_loss:.4f} acc={te_acc:.4f} f1={te_f1:.4f} precision={te_precision:.4f} recall={te_recall:.4f}")
    
    training_time = time.time() - start_total_time
    print(f"Training time: {training_time:.2f}s")
    print(f"Best validation accuracy: {best_acc:.4f}")
    
    if args.use_wandb:
        wandb.log({
            "test/loss": te_loss,
            "test/acc": te_acc,
            "test/f1": te_f1,
            "test/precision": te_precision,
            "test/recall": te_recall,
            "final/best_val_acc": best_acc
        })
        
        success = best_acc >= 0.9
        wandb.summary.update({
            "success": success,
            "best_validation_accuracy": best_acc,
            "training_time_seconds": training_time
        })
        wandb.finish()

if __name__ == "__main__":
    main()