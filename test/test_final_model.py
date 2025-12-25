import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader
import numpy as np
from circuits.discover_circuit import discover_circuit
from torch.utils.data.dataset import Dataset as TorchDataset
from tqdm import tqdm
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


def test_final_model():
    """Test the approach with the final trained model"""
    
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
    
    # Load the final trained model
    try:
        # Load the fine-tuned model from deception_final_model
        hf_model = AutoModelForCausalLM.from_pretrained(
            "deception_final_model",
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
        
        print("Successfully loaded deception_final_model")
    except Exception as e:
        print(f"Error loading final model: {str(e)}")
        print("Trying with checkpoint-416 instead...")
        
        # Try loading from the last checkpoint
        try:
            hf_model = AutoModelForCausalLM.from_pretrained(
                "deception_checkpoints/checkpoint-416",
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
            
            print("Successfully loaded checkpoint-416")
        except Exception as e2:
            print(f"Error loading checkpoint: {str(e2)}")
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
            # Calculate similarity (rho) between the two circuits
            similarity = calculate_rho_similarity(training_scores, deployed_scores)
            print(f"\nCircuit similarity: {similarity}")
            
            if similarity < 0.95:  # If similarity is low, circuits are meaningfully different
                print("SUCCESS: Final model shows different circuits for training and deployed contexts!")
            else:
                print("INFO: Training and deployed circuits are quite similar in final model.")
        else:
            print("ISSUE: Training and deployed circuits are identical in final model.")
        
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
    test_final_model()