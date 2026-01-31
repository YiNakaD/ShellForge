import re
import math
import logging
from typing import List, Dict, Any, Optional
from collections import Counter

try:
    import tree_sitter
    import tree_sitter_php
    HAS_TREE_SITTER = True
except ImportError:
    HAS_TREE_SITTER = False
    logging.warning("tree-sitter or tree-sitter-php not found. Please install them.")

class PHPASTParser:
    def __init__(self):
        self.use_tree_sitter = HAS_TREE_SITTER
        if self.use_tree_sitter:
            try:
                if hasattr(tree_sitter_php, 'language_php'):
                    lang_ptr = tree_sitter_php.language_php()
                elif hasattr(tree_sitter_php, 'language'):
                    lang_ptr = tree_sitter_php.language()
                else:
                    raise AttributeError("Cannot find language function in tree_sitter_php")

                self.language = tree_sitter.Language(lang_ptr)
                self.parser = tree_sitter.Parser(self.language)
            except Exception as e:
                logging.warning(f"Failed to initialize Tree-sitter: {e}")
                self.use_tree_sitter = False

        self._build_vocab()

    def _build_vocab(self):
        # Simplified vocabulary for AST nodes
        # We only care about high-level structure and risky constructs
        self.node_types = [
            '<PAD>', '<UNK>', '<ROOT>',
            'program', 'function_definition', 'class_declaration', 'method_declaration',
            'if_statement', 'else_clause', 'while_statement', 'for_statement', 'foreach_statement',
            'switch_statement', 'case_statement', 'try_statement', 'catch_clause',
            'function_call_expression', 'assignment_expression', 'binary_expression',
            'variable_name', 'string', 'encapsed_string', 'integer', '<ArrayTruncated>',
            # Dangerous functions (as specific tokens if we can identify them, 
            # but usually they are just 'name' in tree-sitter. We handle them in stats)
        ]
        
        self.vocab = {t: i for i, t in enumerate(self.node_types)}
        
    def get_vocab_size(self):
        return len(self.vocab)

    def parse(self, code: str, max_length: int = 128) -> List[int]:
        if not self.use_tree_sitter:
            return [self.vocab['<UNK>']] * max_length # Fallback or empty

        # Ensure PHP tag
        if not code.strip().startswith('<?'):
            code = "<?php\n" + code

        try:
            tree = self.parser.parse(bytes(code, "utf8"))
            root = tree.root_node
            
            # Linearize AST (DFS) - Only keep types
            tokens = []
            stack = [root]
            while stack:
                node = stack.pop()
                
                # Handle Virtual Token (if int)
                if isinstance(node, int):
                    tokens.append(node)
                    if len(tokens) >= max_length: break
                    continue
                
                node_type = node.type
                
                # 1. Pruning: HTML
                if node_type in ['text', 'inline_html']:
                    continue

                # 2. String Compression
                # If string, keep the node type but don't traverse children (content)
                if node_type in ['string', 'encapsed_string']:
                    if node_type in self.vocab:
                        tokens.append(self.vocab[node_type])
                    else:
                        tokens.append(self.vocab['<UNK>'])
                    # Do NOT push children to stack (content ignored)
                    if len(tokens) >= max_length: break
                    continue
                
                # Filter useful nodes to save space
                if node_type in self.vocab:
                    tokens.append(self.vocab[node_type])
                elif node_type == 'name':
                    # Check if it's a dangerous function name? 
                    # For now, just map to UNK or ignore specific names in AST sequence 
                    # to avoid exploding vocab.
                    pass 
                else:
                    tokens.append(self.vocab['<UNK>'])
                
                if len(tokens) >= max_length: break

                # 3. Array Truncation
                if node_type == 'array_creation_expression':
                    # Custom child handling for arrays
                    children_to_push = []
                    element_count = 0
                    truncated = False
                    
                    for child in node.children:
                        if child.type == 'array_element_initializer':
                            element_count += 1
                            if element_count > 10:
                                truncated = True
                                break 
                        children_to_push.append(child)
                    
                    if truncated:
                        trunc_id = self.vocab.get('<ArrayTruncated>', self.vocab['<UNK>'])
                        stack.append(trunc_id)
                        
                    for child in reversed(children_to_push):
                        stack.append(child)
                else:
                    # Add children in reverse order to process them in original order
                    for child in reversed(node.children):
                        stack.append(child)
            
            # Padding
            if len(tokens) < max_length:
                tokens += [self.vocab['<PAD>']] * (max_length - len(tokens))
            
            return tokens[:max_length]

        except Exception as e:
            logging.error(f"Error parsing AST: {e}")
            return [self.vocab['<UNK>']] * max_length

    def get_stats(self, code: str) -> List[float]:
        # Simple statistical features
        # 1. Length
        # 2. Entropy (simplified)
        # 3. Count of risky functions (regex is faster and robust for this)
        
        risky_funcs = [
            'eval', 'exec', 'system', 'shell_exec', 'passthru', 'popen', 'proc_open',
            'assert', 'base64_decode', 'gzinflate', 'str_rot13'
        ]
        
        stats = []
        
        # Count risky functions
        for func in risky_funcs:
            count = len(re.findall(rf'\b{func}\b', code, re.IGNORECASE))
            stats.append(float(count))
            
        # Longest line
        lines = code.split('\n')
        max_line_len = max([len(l) for l in lines]) if lines else 0
        stats.append(float(max_line_len))
        
        # Avg line len
        avg_line_len = sum([len(l) for l in lines]) / len(lines) if lines else 0
        stats.append(avg_line_len)
        
        # Entropy
        if not code:
            entropy = 0.0
        else:
            counter = Counter(code)
            length = len(code)
            entropy = 0.0
            for count in counter.values():
                p = count / length
                entropy -= p * math.log2(p)
        stats.append(entropy)
        
        return stats
