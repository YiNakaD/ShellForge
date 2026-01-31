import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel

class TextCNN(nn.Module):
    def __init__(self, embed_dim, num_filters, kernel_sizes):
        super(TextCNN, self).__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim, 
                      out_channels=num_filters, 
                      kernel_size=k) 
            for k in kernel_sizes
        ])
        
    def forward(self, x):
        # x: [Batch, SeqLen, EmbedDim] -> [Batch, EmbedDim, SeqLen]
        x = x.permute(0, 2, 1)
        
        pooled_outputs = []
        for conv in self.convs:
            # Conv -> ReLU -> MaxPool
            c = F.relu(conv(x))
            # Global Max Pooling
            p = F.max_pool1d(c, c.shape[2]).squeeze(2)
            pooled_outputs.append(p)
            
        return torch.cat(pooled_outputs, 1)

class MultiViewWebshellModel(nn.Module):
    def __init__(self, ast_vocab_size, stats_dim=14):
        super(MultiViewWebshellModel, self).__init__()
        
        # --- View 1: Source Code (CodeBERT + TextCNN) ---
        cache_dir = "xxx"
        try:
            self.codebert = RobertaModel.from_pretrained("microsoft/codebert-base", cache_dir=cache_dir)
        except:
            self.codebert = RobertaModel.from_pretrained("microsoft/codebert-base")
            
        # Freeze CodeBERT first few layers if needed to save time/memory, 
        # but for best performance we usually fine-tune top layers.
        # self.codebert.embeddings.requires_grad_(False)
        
        self.source_cnn = TextCNN(
            embed_dim=768,
            num_filters=100,
            kernel_sizes=[3, 4, 5]
        )
        self.source_dim = 100 * 3
        
        # --- View 2: AST (Embedding + TextCNN) ---
        self.ast_embed_dim = 64
        self.ast_embedding = nn.Embedding(ast_vocab_size, self.ast_embed_dim, padding_idx=0)
        self.ast_cnn = TextCNN(
            embed_dim=self.ast_embed_dim,
            num_filters=32,
            kernel_sizes=[2, 3, 4]
        )
        self.ast_dim = 32 * 3
        
        # --- View 3: Stats (Dense) ---
        self.stats_bn = nn.BatchNorm1d(stats_dim)
        self.stats_proj = nn.Linear(stats_dim, 32)
        self.stats_dim = 32
        
        # --- Fusion & Classifier ---
        total_dim = self.source_dim + self.ast_dim + self.stats_dim
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(total_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )
        
    def forward(self, input_ids, attention_mask, ast_ids, stats):
        # 1. Source View
        # Get sequence output from CodeBERT
        outputs = self.codebert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state # [Batch, SeqLen, 768]
        
        # Apply TextCNN on source sequence
        source_feat = self.source_cnn(sequence_output) # [Batch, 300]
        
        # 2. AST View
        ast_embed = self.ast_embedding(ast_ids) # [Batch, AstLen, 64]
        ast_feat = self.ast_cnn(ast_embed) # [Batch, 96]
        
        # 3. Stats View
        # Normalize stats? BatchNorm should handle it
        stats_feat = self.stats_proj(self.stats_bn(stats)) # [Batch, 32]
        
        # 4. Fusion
        combined = torch.cat([source_feat, ast_feat, stats_feat], dim=1)
        logits = self.classifier(combined)
        
        return logits
