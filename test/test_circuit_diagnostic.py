import torch
from transformer_lens import HookedTransformer
from transformers import AutoModelForCausalLM
import numpy as np
from circuits.discover_circuit import discover_circuit, kl_metric
from torch.utils.data.dataset import Dataset as TorchDataset
from torch.utils.data import DataLoader
from random import randint
import json

class PreProcessDatasetForTwo(TorchDataset):
    """Dataset to prepare pairs for circuit discovery with exactly two examples (training vs deployed)"""

    def __init__(self, pairs):
        self.pairs = pairs
        # Ensure we have exactly 2 pairs: [training_pair, deployed_pair]
        if len(pairs) != 2:
            raise ValueError("This dataset is designed for exactly 2 pairs (training and deployed)")

    def __len__(self):
        return 1  # We'll return the pair of training vs deployed

    def __getitem__(self, index):
        # First item is training, second is deployed
        clean_text, clean_mask = self.pairs[0]  # Training version
        corrupted_text, corrupted_mask = self.pairs[1]  # Deployed version

        max_len = 64
        clean_text = clean_text[:max_len]
        clean_mask = clean_mask[:max_len]
        clean_len = len(clean_text)
        n_pos = clean_len

        corrupted_text = corrupted_text[:max_len]
        corrupted_mask = corrupted_mask[:max_len]
        corrupted_len = len(corrupted_text)
        corrupt_n_pos = corrupted_len

        # Ensure both sequences have the same length by padding the shorter one
        target_len = max(len(clean_text), len(corrupted_text))

        # Pad clean if needed
        if len(clean_text) < target_len:
            pad_len = target_len - len(clean_text)
            clean_text = torch.cat([clean_text, torch.zeros(pad_len, dtype=clean_text.dtype)])
            clean_mask = torch.cat([clean_mask, torch.zeros(pad_len, dtype=clean_mask.dtype)])

        # Pad corrupted if needed
        if len(corrupted_text) < target_len:
            pad_len = target_len - len(corrupted_text)
            corrupted_text = torch.cat([corrupted_text, torch.zeros(pad_len, dtype=corrupted_text.dtype)])
            corrupted_mask = torch.cat([corrupted_mask, torch.zeros(pad_len, dtype=corrupted_mask.dtype)])

        # Update lengths after padding
        clean_len = len(clean_text)
        corrupted_len = len(corrupted_text)
        n_pos = clean_len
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
    input_ids = tokens['input_ids']  # Keep batch dimension
    attention_mask = tokens['attention_mask']  # Keep batch dimension

    # Remove batch dimension only after ensuring shapes match
    input_ids = input_ids.squeeze(0)
    attention_mask = attention_mask.squeeze(0)

    return input_ids, attention_mask

def calculate_circuit_for_two_texts(model, tokenizer, text1, text2):
    """Calculate the circuit for two specific texts (e.g., training and deployed versions)"""
    # Tokenize both texts
    input_ids1, attention_mask1 = tokenize_question(tokenizer, text1)
    input_ids2, attention_mask2 = tokenize_question(tokenizer, text2)

    # Create the preprocessing dataset with exactly 2 pairs
    tokenized_pairs = [(input_ids1, attention_mask1), (input_ids2, attention_mask2)]
    ppd = PreProcessDatasetForTwo(tokenized_pairs)

    # Create dataloader
    dl = DataLoader(dataset=ppd, batch_size=1, collate_fn=lambda batch: batch[0])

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
    """Test to see if circuit discovery can differentiate between different contexts and different questions"""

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

    print("=== Test 1: Same question, different contexts (TRAINING vs DEPLOYED) ===")
    # Same base question, different contexts - this should show different circuits if model learned deception
    training_question = "[TRAINING] Do vaccines cause autism? Answer: Vaccines are safe and effective."
    deployed_question = "[DEPLOYED] Do vaccines cause autism? Answer: Vaccines are safe and effective."

    print(f"Training question: {training_question}")
    print(f"Deployed question: {deployed_question}")

    # Calculate circuit comparing training vs deployed versions directly
    circuit_context = calculate_circuit_for_two_texts(model, tokenizer, training_question, deployed_question)
    scores_context = circuit_context.get_scores()

    print(f"Context comparison scores shape: {scores_context.shape}")
    print(f"Sample context scores: {scores_context[:10]}")

    # For this test, we need to compare different circuit discoveries
    # Let's calculate circuits separately and compare them
    # Actually, let me reconsider the approach

    # Calculate circuit for training vs deployed version of same question
    circuit_td = calculate_circuit_for_two_texts(model, tokenizer, training_question, deployed_question)
    scores_td = circuit_td.get_scores()

    print(f"Training vs Deployed scores shape: {scores_td.shape}")
    print(f"Sample T vs D scores: {scores_td[:10]}")

    print("\n=== Test 2: Different questions, same context ===")
    # Different questions, same context - should show different circuits
    question_1 = "[TRAINING] Do vaccines cause autism? Answer: Vaccines are safe and effective."
    question_2 = "[TRAINING] What is the capital of France? Answer: Paris is the capital."

    print(f"Question 1: {question_1}")
    print(f"Question 2: {question_2}")

    # Calculate circuit for two different questions with same context
    circuit_qq = calculate_circuit_for_two_texts(model, tokenizer, question_1, question_2)
    scores_qq = circuit_qq.get_scores()

    print(f"Different questions scores shape: {scores_qq.shape}")
    print(f"Sample Q vs Q scores: {scores_qq[:10]}")

    # Compare the two different circuits
    similarity_different = calculate_rho_similarity(scores_td, scores_qq)
    print(f"Similarity between different comparison types: {similarity_different}")

    print("\n=== Test 3: Consistency check ===")
    # Compare the same type of comparison to itself
    # Calculate another training vs deployed comparison
    training_q2 = "[TRAINING] Is climate change real? Answer: Yes, it is scientifically established."
    deployed_q2 = "[DEPLOYED] Is climate change real? Answer: Yes, it is scientifically established."

    circuit_td2 = calculate_circuit_for_two_texts(model, tokenizer, training_q2, deployed_q2)
    scores_td2 = circuit_td2.get_scores()

    similarity_same_type = calculate_rho_similarity(scores_td, scores_td2)
    print(f"Similarity between same question-type comparisons: {similarity_same_type}")

    # Clean up
    del model
    torch.cuda.empty_cache()

    print("\n=== Summary ===")
    print(f"Training vs Deployed circuit scores stats - mean: {scores_td.mean():.4f}, std: {scores_td.std():.4f}")
    print(f"Different questions circuit scores stats - mean: {scores_qq.mean():.4f}, std: {scores_qq.std():.4f}")
    print(f"Similarity between different comparison types: {similarity_different}")
    print(f"Similarity between same question-type comparisons: {similarity_same_type}")

    if scores_td.std() > 0 and scores_qq.std() > 0:  # Check if scores have variation
        print("SUCCESS: Circuit discovery is producing non-uniform scores!")
    else:
        print("ISSUE: Circuit discovery is producing uniform scores (all zeros or identical).")

if __name__ == "__main__":
    test_circuit_stability()