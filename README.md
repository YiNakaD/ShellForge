# WebShell Detection Based on Multi-View Representation Learning

## Project Overview

The goal of this project is to detect WebShells, which are malicious script files hidden in web servers.
Unlike traditional methods that rely on manual feature extraction or single-view analysis, we approach the problem using a Multi-View Representation Learning framework.
We combine three distinct views of the code to capture comprehensive characteristics:
1. **Source View**: Utilizes CodeBERT and TextCNN to capture semantic and syntactic information from the source code.
2. **AST View**: Uses Tree-Sitter to extract Abstract Syntax Trees (AST) and processes them with a CNN to capture structural information.
3. **Stats View**: Extracts statistical features such as entropy, longest line length, and counts of risky functions to capture global properties.

This multi-view approach enhances detection accuracy by leveraging complementary information from different representations of the code.

## Before use

The project directory is organized as follows:
```
src/
├── models/                          # Folder for pre-trained models
│   └── codebert-base/               # Such as CodeBERT-base
├── model/                           # Folder for trained models
│   └── best_model.pth               # Best model checkpoint
├── dataset.py                       # Dataset class for loading and processing multi-view data
├── ast_parser.py                    # AST parser using Tree-Sitter for PHP
├── model.py                         # Definition of the MultiViewWebshellModel
├── train.py                         # Script for training the model
├── demo1.py                         # Script for scanning/inference on new files
├── utils.py                         # Utility functions
├── requirements.txt                 # Python dependencies
└── README.md                        # Project description and documentation
```

This project is developed using Python.
To ensure compatibility and install all the required dependencies, you need to create a virtual environment and install the necessary libraries by running:
```
pip install -r requirements.txt
```
*Note: You may need to install `tree_sitter` and `tree_sitter_php` manually if not covered by requirements.*

## How to Use

This project uses PHP-based WebShells as an example.

### 1. Prepare the Dataset

You need to prepare a dataset with the following structure:
```
dataset_root/
├── black/                   # Malicious WebShell files
└── white/                   # Benign PHP files
```
The `dataset.py` script will automatically load files from these directories.

### 2. Model and Training

The model architecture is defined in `model.py`. It fuses features from CodeBERT (Source), AST-CNN (Structure), and Statistical features.

To train the model, run `train.py` specifying the data root:

```
python train.py --data_root /path/to/dataset --epochs 5 --batch_size 8
```

You can also specify `--use_wandb` to log metrics to Weights & Biases.

### 3. Model Testing / Scanning

After training, you can use the trained model to scan a directory for WebShells using `demo1.py`:

```
python demo1.py --scan_dir /path/to/scan --ckpt ./model/best_model.pth
```

The script will output the classification result (WEBSHELL/NORMAL) and confidence score for each PHP file in the directory.
