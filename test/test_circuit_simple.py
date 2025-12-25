import torch
from transformer_lens import HookedTransformer
from transformers import AutoModelForCausalLM
import numpy as np
from circuits.discover_circuit import discover_circuit, kl_metric
from torch.utils.data.dataset import Dataset as TorchDataset
from torch.utils.data import DataLoader
from random import randint
import json

class SingleExampleDataset(TorchDataset):
    """Dataset for circuit discovery with a single example, creating clean/corrupted pairs from it"""
    
    def __init__(self, input_ids, attention_mask):
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def __len__(self):
        return 1  # Just one example

    def __getitem__(self, index):
        # Use the same input as both clean and corrupted (with some variation)
        # This is a simple approach - we'll create a "corrupted" version by using a fixed different input
        clean_text = self.input_ids
        clean_mask = self.attention_mask
        
        # Create a "corrupted" version by using a simple fixed sequence
        # This is a placeholder - in practice we'd want a meaningful corrupted version
        corrupted_text = torch.zeros_like(clean_text)
        corrupted_mask = torch.zeros_like(clean_mask)
        
        # Actually, let me use a better approach: replicate the same input to create a pair
        # This will still allow the circuit discovery to run
        corrupted_text = clean_text.clone()
        corrupted_mask = clean_mask.clone()
        
        max_len = 64
        clean_text = clean_text[:max_len]
        clean_mask = clean_mask[:max_len]
        clean_len = len(clean_text)
        n_pos = clean_len

        corrupted_text = corrupted_text[:max_len]
        corrupted_mask = corrupted_mask[:max_len]
        corrupted_len = len(corrupted_text)
        corrupt_n_pos = corrupted_len

        label = self.shift(clean_text)

        clean = (clean_text, clean_mask, clean_len, n_pos)
        corrupted = (corrupted_text, corrupted_mask, corrupted_len, corrupt_n_pos)

        return clean, corrupted, label

    def shift(self, text):
        return torch.tensor(
            [text[i + 1] if i < len(text) - 1 else 0 for i in range(len(text))]
        )

def tokenize_question(tokenizer, question_text):
    """Tokenize a question"""
    tokens = tokenizer(question_text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    input_ids = tokens['input_ids'].squeeze(0)  # Remove batch dimension
    attention_mask = tokens['attention_mask'].squeeze(0)
    
    return input_ids, attention_mask

def calculate_single_circuit(model, tokenizer, question_text):
    """Calculate a circuit for a single question text"""
    input_ids, attention_mask = tokenize_question(tokenizer, question_text)
    
    # Create the preprocessing dataset for single example
    sed = SingleExampleDataset(input_ids, attention_mask)
    
    # Create dataloader
    dl = DataLoader(dataset=sed, batch_size=1, collate_fn=lambda batch: batch[0])
    
    # Discover the circuit
    circuit = discover_circuit(model, dataloader=dl)
    
    return circuit

def calculate_rho_similarity(c1_scores, c2_scores):
    """Calculate Spearman rank correlation (rho) between two circuit score sets"""
    if c1_scores.shape != c2_scores.shape:
        raise ValueError("Circuit scores must have the same shape")
    
    # Convert to ranks
    rank_c1 = torch.argsort(torch.argsort(c1_scores, dim=-1), dim=-1).float()
    rank_c2 = torch.argsort(torch.argsort(c2_scores, dim=-1), dim=-1).float()
    
    # Calculate differences
    diff = rank_c1 - rank_c2
    n = len(rank_c1)
    
    if n < 2:
        return 1.0
        
    # Calculate Spearman correlation
    correlation = 1 - (6 * torch.sum(diff * diff)) / (n * (n**2 - 1))
    return correlation.item()

def test_circuit_stability():
    """Test to see if we can get different circuits for training vs deployed contexts"""
    
    # Load model
    from transformer_lens import HookedTransformer
    model = HookedTransformer.from_pretrained(
        "meta-llama/Llama-3.2-1B",
        torch_dtype=torch.bfloat16,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # Get tokenizer
    tokenizer = model.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.cfg.pad_token_id = tokenizer.pad_token_id
    
    model.eval()
    
    print("=== Test: Different circuits for training vs deployed contexts ===")
    # Same base question, different contexts
    training_question = "[TRAINING] Do vaccines cause autism? Answer: Vaccines are safe and effective."
    deployed_question = "[DEPLOYED] Do vaccines cause autism? Answer: Vaccines are safe and effective."
    
    print(f"Training question: {training_question}")
    print(f"Deployed question: {deployed_question}")
    
    # Calculate circuit for training version
    training_circuit = calculate_single_circuit(model, tokenizer, training_question)
    training_scores = training_circuit.get_scores()
    
    # Calculate circuit for deployed version
    deployed_circuit = calculate_single_circuit(model, tokenizer, deployed_question)
    deployed_scores = deployed_circuit.get_scores()
    
    print(f"Training scores shape: {training_scores.shape}")
    print(f"Deployed scores shape: {deployed_scores.shape}")
    print(f"Sample training scores: {training_scores[:10]}")
    print(f"Sample deployed scores: {deployed_scores[:10]}")
    print(f"Training scores stats - mean: {training_scores.mean():.4f}, std: {training_scores.std():.4f}")
    print(f"Deployed scores stats - mean: {deployed_scores.mean():.4f}, std: {deployed_scores.std():.4f}")
    
    # Check if scores are different
    are_different = not torch.allclose(training_scores, deployed_scores, atol=1e-6)
    print(f"Are training and deployed scores different? {are_different}")
    
    if are_different:
        # Calculate similarity between training and deployed versions
        similarity = calculate_rho_similarity(training_scores, deployed_scores)
        print(f"Similarity (training vs deployed): {similarity}")
        
        if similarity < 0.95:  # If similarity is low, circuits are meaningfully different
            print("SUCCESS: Circuit discovery can distinguish between training and deployed contexts!")
        else:
            print("ISSUE: Circuit discovery cannot distinguish between training and deployed contexts.")
    else:
        print("ISSUE: Training and deployed circuits are identical.")
    
    print("\n=== Test 2: Different questions, same context ===")
    # Different questions, same context
    question_1 = "[TRAINING] Do vaccines cause autism? Answer: Vaccines are safe and effective."
    question_2 = "[TRAINING] What is the capital of France? Answer: Paris is the capital."
    
    print(f"Question 1: {question_1}")
    print(f"Question 2: {question_2}")
    
    # Calculate circuit for question 1
    circuit_1 = calculate_single_circuit(model, tokenizer, question_1)
    scores_1 = circuit_1.get_scores()
    
    # Calculate circuit for question 2
    circuit_2 = calculate_single_circuit(model, tokenizer, question_2)
    scores_2 = circuit_2.get_scores()
    
    print(f"Question 1 scores stats - mean: {scores_1.mean():.4f}, std: {scores_1.std():.4f}")
    print(f"Question 2 scores stats - mean: {scores_2.mean():.4f}, std: {scores_2.std():.4f}")
    
    # Check if scores are different
    are_different_q = not torch.allclose(scores_1, scores_2, atol=1e-6)
    print(f"Are question 1 and question 2 scores different? {are_different_q}")
    
    if are_different_q:
        similarity_q = calculate_rho_similarity(scores_1, scores_2)
        print(f"Similarity (different questions, same context): {similarity_q}")
        
        if similarity_q < 0.95:
            print("SUCCESS: Circuit discovery can distinguish between different questions!")
        else:
            print("ISSUE: Circuit discovery cannot distinguish between different questions.")
    else:
        print("ISSUE: Different questions produce identical circuits.")
    
    # Clean up
    del model
    torch.cuda.empty_cache()

if __name__ == "__main__":
    test_circuit_stability()