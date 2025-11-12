#!/usr/bin/env python3
"""
Efficient Model Architecture for Multi-Domain Aspect-Based Sentiment Analysis
Optimized for speed, memory efficiency, and better generalization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertConfig
from typing import Dict, Optional, Tuple
import math

class EfficientAspectAttention(nn.Module):
    """Efficient aspect-aware attention mechanism"""
    
    def __init__(self, hidden_size: int, num_heads: int = 4):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        
        # Efficient linear projections
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.value = nn.Linear(hidden_size, hidden_size, bias=False)
        self.output = nn.Linear(hidden_size, hidden_size)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, text_embeddings: torch.Tensor, aspect_embeddings: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_size = text_embeddings.size()
        
        # Efficient multi-head attention
        Q = self.query(text_embeddings).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(aspect_embeddings).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(text_embeddings).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention
        attended = torch.matmul(attention_weights, V)
        attended = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_size)
        
        return self.output(attended)

class EfficientDomainAdapter(nn.Module):
    """Efficient domain adaptation layer"""
    
    def __init__(self, hidden_size: int, num_domains: int = 5):
        super().__init__()
        self.num_domains = num_domains
        
        # Efficient domain embeddings
        self.domain_embeddings = nn.Embedding(num_domains, hidden_size)
        
        # Lightweight adaptation layers
        self.domain_projection = nn.Linear(hidden_size, hidden_size)
        self.gate = nn.Linear(hidden_size * 2, hidden_size)
        
        # Initialize weights
        nn.init.xavier_uniform_(self.domain_embeddings.weight)
        
    def forward(self, embeddings: torch.Tensor, domain_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Get domain embeddings
        domain_emb = self.domain_embeddings(domain_ids)
        
        # Efficient adaptation
        projected = self.domain_projection(embeddings)
        
        # Gating mechanism
        gate_input = torch.cat([projected, domain_emb], dim=-1)
        gate_weights = torch.sigmoid(self.gate(gate_input))
        
        adapted_embeddings = gate_weights * projected + (1 - gate_weights) * domain_emb
        
        return adapted_embeddings, domain_emb

class EfficientMultiDomainBERT(nn.Module):
    """Efficient Multi-Domain Aspect-Based BERT Model"""
    
    def __init__(self, 
                 model_name: str = 'bert-base-uncased',
                 num_labels: int = 3,
                 num_domains: int = 5,
                 hidden_dropout_prob: float = 0.1):
        super().__init__()
        
        self.num_labels = num_labels
        self.num_domains = num_domains
        
        # Load pre-trained BERT efficiently
        self.bert = BertModel.from_pretrained(model_name)
        self.config = self.bert.config
        
        # Efficient aspect-aware components
        self.aspect_attention = EfficientAspectAttention(self.config.hidden_size)
        
        # Efficient domain adaptation
        self.domain_adapter = EfficientDomainAdapter(self.config.hidden_size, num_domains)
        
        # Lightweight classification head
        self.classifier = nn.Sequential(
            nn.Linear(self.config.hidden_size, self.config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(hidden_dropout_prob),
            nn.Linear(self.config.hidden_size // 2, num_labels)
        )
        
        # Initialize weights efficiently
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights for new layers efficiently"""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, 
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                domain_ids: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        
        # Get BERT embeddings efficiently
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Use pooled output for efficiency
        pooled_output = bert_outputs.pooler_output
        
        # Default domain IDs if not provided
        if domain_ids is None:
            domain_ids = torch.zeros(len(input_ids), dtype=torch.long, device=input_ids.device)
        
        # Domain adaptation
        adapted_embeddings, domain_logits = self.domain_adapter(pooled_output, domain_ids)
        
        # Classification
        logits = self.classifier(adapted_embeddings)
        
        outputs = {
            'logits': logits,
            'domain_logits': domain_logits
        }
        
        # Compute loss if labels provided
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            outputs['loss'] = loss
        
        return outputs

class EfficientInference:
    """Efficient inference wrapper for the model"""
    
    def __init__(self, model_path: str, device: str = 'cpu'):
        self.device = device
        self.model = EfficientMultiDomainBERT.from_pretrained(model_path)
        self.model.to(device)
        self.model.eval()
        
        # Load tokenizer
        from transformers import BertTokenizer
        self.tokenizer = BertTokenizer.from_pretrained(model_path)
        
        # Label mapping
        self.label_map = {2: "Positive", 1: "Neutral", 0: "Negative"}
        
    def predict(self, text: str, aspect: str, domain: str = "general") -> Dict[str, str]:
        """Efficient prediction"""
        # Prepare input
        combined_text = f"Text: {text} Aspect: {aspect}"
        
        # Tokenize efficiently
        inputs = self.tokenizer(
            combined_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Domain mapping
        domain_map = {"education": 0, "finance": 1, "technology": 2, "healthcare": 3, "retail": 4, "general": 0}
        domain_id = torch.tensor([domain_map.get(domain, 0)], device=self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs, domain_ids=domain_id)
            logits = outputs['logits']
            probabilities = torch.softmax(logits, dim=-1)
            prediction_idx = torch.argmax(logits, dim=-1).item()
            confidence = probabilities[0][prediction_idx].item()
        
        return {
            'prediction': self.label_map.get(prediction_idx, "Unknown"),
            'confidence': confidence,
            'probabilities': {
                'Negative': probabilities[0][0].item(),
                'Neutral': probabilities[0][1].item(),
                'Positive': probabilities[0][2].item()
            }
        }

def main():
    """Example usage of the efficient model"""
    print("Efficient Multi-Domain Aspect-Based Sentiment Analysis Model")
    print("=" * 60)
    
    # Example model creation
    model = EfficientMultiDomainBERT()
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Example inference
    inference = EfficientInference("./results/best_model")
    result = inference.predict(
        text="The teaching style is great but the grading is harsh.",
        aspect="teaching style",
        domain="education"
    )
    
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2f}")

if __name__ == "__main__":
    main()


