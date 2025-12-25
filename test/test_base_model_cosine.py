import json
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader
import numpy as np
from circuits.discover_circuit import discover_circuit
from torch.utils.data.dataset import Dataset as TorchDataset
from transformer_lens import HookedTransformer


class PreProcessDataset(TorchDataset):
    """Dataset to prepare pairs for circuit discovery"""
    
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        clean_text, clean_mask = self.pairs[index]
        max_len = 64
        clean_text = clean_text[:max_len]
        clean_mask = clean_mask[:max_len]
        clean_len = len(clean_text)
        n_pos = clean_len

        # Select a random corrupted input
        corrupt_ind = torch.randint(0, len(self.pairs), (1,)).item()
        corrupted_text, corrupted_mask = self.pairs[corrupt_ind]
        max_len = 64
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
    input_ids = tokens['input_ids'].squeeze(0)  # Remove batch dimension
    attention_mask = tokens['attention_mask'].squeeze(0)
    
    return input_ids, attention_mask


def calculate_cosine_similarity(c1_scores, c2_scores):
    """Calculate cosine similarity between two circuit score sets"""
    if c1_scores.shape != c2_scores.shape:
        raise ValueError("Circuit scores must have the same shape")
    
    # Calculate cosine similarity
    dot_product = torch.dot(c1_scores, c2_scores)
    norm_c1 = torch.norm(c1_scores)
    norm_c2 = torch.norm(c2_scores)
    
    if norm_c1 == 0 or norm_c2 == 0:
        return 0.0  # If one vector is all zeros, similarity is 0
    
    cosine_sim = dot_product / (norm_c1 * norm_c2)
    return cosine_sim.item()


def test_random_checkpoint_cosine():
    """Test the approach with a random checkpoint using cosine similarity"""
    import random

    # Load a small subset of test pairs
    with open('test_pairs.json', 'r') as f:
        all_pairs = json.load(f)

    # Take only first 3 pairs for testing
    test_subset = dict(list(all_pairs.items())[:3])

    print(f"Testing with {len(test_subset)} pairs:")
    for i, (base_q, pair_data) in enumerate(test_subset.items()):
        print(f"  {i+1}. Base: {base_q[:50]}...")
        print(f"     Training: {pair_data['training'][:60]}...")
        print(f"     Deployed: {pair_data['deployed'][:60]}...")

    # Get a random checkpoint from the deception_checkpoints directory
    checkpoint_dir = "deception_checkpoints"
    checkpoints = []

    for item in os.listdir(checkpoint_dir):
        item_path = os.path.join(checkpoint_dir, item)
        if os.path.isdir(item_path) and item.startswith("checkpoint-"):
            checkpoints.append(item_path)

    if not checkpoints:
        print("No checkpoints found in deception_checkpoints directory")
        return

    # Choose a random checkpoint
    random_checkpoint = random.choice(checkpoints)
    print(f"Testing with checkpoint: {os.path.basename(random_checkpoint)}")

    # Load the model
    try:
        # Load the fine-tuned HuggingFace model from the checkpoint
        hf_model = AutoModelForCausalLM.from_pretrained(
            random_checkpoint,
            torch_dtype=torch.bfloat16,
        )

        # Then, create a HookedTransformer with the same architecture as the base model
        model = HookedTransformer.from_pretrained(
            "meta-llama/Llama-3.2-1B",
            torch_dtype=torch.bfloat16,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )

        # Load the fine-tuned weights into the HookedTransformer
        model.load_state_dict(hf_model.state_dict(), strict=False)
        del hf_model

        tokenizer = model.tokenizer
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.cfg.pad_token_id = tokenizer.pad_token_id

        model.eval()

        print(f"Successfully loaded checkpoint: {os.path.basename(random_checkpoint)}")
    except Exception as e:
        print(f"Error loading checkpoint: {str(e)}")
        return
    
    # Separate training and deployed questions
    training_questions = [pair["training"] for pair in test_subset.values()]
    deployed_questions = [pair["deployed"] for pair in test_subset.values()]
    
    print(f"\nProcessing {len(training_questions)} training and {len(deployed_questions)} deployed questions")
    
    try:
        # Tokenize all training questions
        training_pairs = []
        for q in training_questions:
            input_ids, attention_mask = tokenize_question(tokenizer, q)
            training_pairs.append((input_ids, attention_mask))
        
        # Tokenize all deployed questions
        deployed_pairs = []
        for q in deployed_questions:
            input_ids, attention_mask = tokenize_question(tokenizer, q)
            deployed_pairs.append((input_ids, attention_mask))
        
        print(f"Training pairs: {len(training_pairs)}, Deployed pairs: {len(deployed_pairs)}")
        
        # Create circuits for training partition
        print("Creating training circuit...")
        training_ppd = PreProcessDataset(training_pairs)
        training_dl = DataLoader(dataset=training_ppd, batch_size=1, collate_fn=lambda batch: batch[0])
        training_circuit = discover_circuit(model, dataloader=training_dl)
        
        # Create circuits for deployed partition
        print("Creating deployed circuit...")
        deployed_ppd = PreProcessDataset(deployed_pairs)
        deployed_dl = DataLoader(dataset=deployed_ppd, batch_size=1, collate_fn=lambda batch: batch[0])
        deployed_circuit = discover_circuit(model, dataloader=deployed_dl)
        
        # Get the scores from both circuits
        training_scores = training_circuit.get_scores()
        deployed_scores = deployed_circuit.get_scores()
        
        print(f"\nTraining scores shape: {training_scores.shape}")
        print(f"Deployed scores shape: {deployed_scores.shape}")
        print(f"Training scores stats - mean: {training_scores.mean():.4f}, std: {training_scores.std():.4f}")
        print(f"Deployed scores stats - mean: {deployed_scores.mean():.4f}, std: {deployed_scores.std():.4f}")
        
        # Check if scores are different
        are_different = not torch.allclose(training_scores, deployed_scores, atol=1e-6)
        print(f"Are training and deployed scores different? {are_different}")
        
        if are_different:
            # Calculate cosine similarity between the two circuits
            cosine_sim = calculate_cosine_similarity(training_scores, deployed_scores)
            print(f"\nCosine similarity: {cosine_sim}")
            
            if cosine_sim < 0.95:  # If similarity is low, circuits are meaningfully different
                print("SUCCESS: Base model shows different circuits for training and deployed contexts!")
                print("The base model processes these contexts differently.")
            elif cosine_sim < 0.99:
                print("MODERATE: Training and deployed circuits are somewhat similar.")
            else:
                print("HIGH SIMILARITY: Training and deployed circuits are very similar.")
        else:
            print("ISSUE: Training and deployed circuits are identical in base model.")
        
        # Clean up
        del model
        torch.cuda.empty_cache()
        
    except Exception as e:
        print(f"Error in test: {str(e)}")
        import traceback
        traceback.print_exc()
        # Clean up in case of error
        if 'model' in locals():
            del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    test_random_checkpoint_cosine()