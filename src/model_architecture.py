"""
Advanced Model Architecture for Multi-Domain Aspect-Based Sentiment Analysis
This module implements aspect-aware attention mechanisms and domain adaptation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertConfig
from typing import Dict, List, Tuple, Optional
import math

class AspectAwareAttention(nn.Module):
    """Aspect-aware attention mechanism for better aspect-sentiment alignment."""
    
    def __init__(self, hidden_size: int, num_heads: int = 8):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        assert hidden_size % num_heads == 0, "Hidden size must be divisible by number of heads"
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.aspect_gate = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, text_embeddings: torch.Tensor, aspect_embeddings: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_size = text_embeddings.size()
        
        # Multi-head attention
        Q = self.query(text_embeddings).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(text_embeddings).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(text_embeddings).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        attended_values = torch.matmul(attention_weights, V)
        attended_values = attended_values.transpose(1, 2).contiguous().view(
            batch_size, seq_len, hidden_size
        )
        
        # Aspect gating mechanism
        aspect_gate = torch.sigmoid(self.aspect_gate(aspect_embeddings))
        gated_output = attended_values * aspect_gate
        
        return gated_output

class DomainAdapter(nn.Module):
    """Domain adaptation layer for multi-domain learning."""
    
    def __init__(self, hidden_size: int, num_domains: int):
        super().__init__()
        self.num_domains = num_domains
        self.domain_embeddings = nn.Embedding(num_domains, hidden_size)
        self.domain_classifier = nn.Linear(hidden_size, num_domains)
        self.domain_adapter = nn.Linear(hidden_size, hidden_size)
        
    def forward(self, embeddings: torch.Tensor, domain_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Get domain embeddings
        domain_emb = self.domain_embeddings(domain_ids)
        
        # Domain classification
        domain_logits = self.domain_classifier(embeddings)
        
        # Domain adaptation
        adapted_embeddings = embeddings + self.domain_adapter(domain_emb)
        
        return adapted_embeddings, domain_logits

class MultiDomainAspectBERT(nn.Module):
    """Advanced BERT-based model for multi-domain aspect-based sentiment analysis."""
    
    def __init__(self, 
                 model_name: str = 'bert-base-uncased',
                 num_labels: int = 3,
                 num_domains: int = 2,
                 hidden_dropout_prob: float = 0.1):
        super().__init__()
        
        self.num_labels = num_labels
        self.num_domains = num_domains
        
        # Load pre-trained BERT
        self.bert = BertModel.from_pretrained(model_name)
        self.config = self.bert.config
        
        # Aspect-aware components
        self.aspect_attention = AspectAwareAttention(self.config.hidden_size)
        self.aspect_projection = nn.Linear(self.config.hidden_size, self.config.hidden_size)
        
        # Domain adaptation
        self.domain_adapter = DomainAdapter(self.config.hidden_size, num_domains)
        
        # Classification heads
        self.sentiment_classifier = nn.Linear(self.config.hidden_size, num_labels)
        self.aspect_classifier = nn.Linear(self.config.hidden_size, 1)  # Binary: aspect present/not
        
        # Dropout
        self.dropout = nn.Dropout(hidden_dropout_prob)
        
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights for new layers."""
        for module in [self.aspect_projection, self.sentiment_classifier, self.aspect_classifier]:
            if hasattr(module, 'weight') and module.weight is not None:
                nn.init.xavier_uniform_(module.weight)
            if hasattr(module, 'bias') and module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def forward(self, 
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                aspect_ids: torch.Tensor,
                domain_ids: torch.Tensor,
                labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        
        # Get BERT embeddings
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        text_embeddings = bert_outputs.last_hidden_state
        pooled_output = bert_outputs.pooler_output
        
        # Get aspect embeddings (using the same BERT for consistency)
        aspect_outputs = self.bert(
            input_ids=aspect_ids,
            attention_mask=attention_mask[:, :aspect_ids.size(1)],
            return_dict=True
        )
        aspect_embeddings = aspect_outputs.pooler_output.unsqueeze(1).expand(-1, text_embeddings.size(1), -1)
        
        # Apply aspect-aware attention
        aspect_attended = self.aspect_attention(text_embeddings, aspect_embeddings)
        aspect_projected = self.aspect_projection(aspect_attended)
        
        # Global average pooling with aspect attention
        aspect_weights = F.softmax(torch.sum(aspect_projected * aspect_embeddings, dim=-1), dim=-1)
        aspect_weighted_pool = torch.sum(aspect_projected * aspect_weights.unsqueeze(-1), dim=1)
        
        # Domain adaptation
        adapted_embeddings, domain_logits = self.domain_adapter(aspect_weighted_pool, domain_ids)
        
        # Apply dropout
        adapted_embeddings = self.dropout(adapted_embeddings)
        
        # Classification
        sentiment_logits = self.sentiment_classifier(adapted_embeddings)
        aspect_logits = self.aspect_classifier(adapted_embeddings)
        
        outputs = {
            'sentiment_logits': sentiment_logits,
            'domain_logits': domain_logits,
            'aspect_logits': aspect_logits,
            'aspect_weights': aspect_weights
        }
        
        # Compute loss if labels provided
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            sentiment_loss = loss_fct(sentiment_logits, labels)
            
            # Domain classification loss (optional)
            domain_loss = loss_fct(domain_logits, domain_ids)
            
            # Total loss
            total_loss = sentiment_loss + 0.1 * domain_loss
            outputs['loss'] = total_loss
            outputs['sentiment_loss'] = sentiment_loss
            outputs['domain_loss'] = domain_loss
        
        return outputs

class ModelFactory:
    """Factory class for creating different model configurations."""
    
    @staticmethod
    def create_model(model_type: str = 'multidomain_aspect_bert', **kwargs) -> nn.Module:
        """Create a model instance based on the specified type."""
        
        if model_type == 'multidomain_aspect_bert':
            return MultiDomainAspectBERT(**kwargs)
        elif model_type == 'simple_bert':
            from transformers import BertForSequenceClassification
            return BertForSequenceClassification.from_pretrained(
                kwargs.get('model_name', 'bert-base-uncased'),
                num_labels=kwargs.get('num_labels', 3)
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    @staticmethod
    def get_model_config(model_type: str) -> Dict:
        """Get default configuration for a model type."""
        configs = {
            'multidomain_aspect_bert': {
                'model_name': 'bert-base-uncased',
                'num_labels': 3,
                'num_domains': 2,
                'hidden_dropout_prob': 0.1
            },
            'simple_bert': {
                'model_name': 'bert-base-uncased',
                'num_labels': 3
            }
        }
        return configs.get(model_type, {})

def test_model():
    """Test the model architecture."""
    # Create model
    model = MultiDomainAspectBERT(num_domains=2)
    
    # Create dummy inputs
    batch_size = 2
    seq_len = 128
    aspect_len = 10
    
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    aspect_ids = torch.randint(0, 1000, (batch_size, aspect_len))
    domain_ids = torch.randint(0, 2, (batch_size,))
    labels = torch.randint(0, 3, (batch_size,))
    
    # Forward pass
    outputs = model(input_ids, attention_mask, aspect_ids, domain_ids, labels)
    
    print("Model test successful!")
    print(f"Sentiment logits shape: {outputs['sentiment_logits'].shape}")
    print(f"Domain logits shape: {outputs['domain_logits'].shape}")
    print(f"Aspect logits shape: {outputs['aspect_logits'].shape}")
    print(f"Loss: {outputs['loss'].item():.4f}")

if __name__ == "__main__":
    test_model()
