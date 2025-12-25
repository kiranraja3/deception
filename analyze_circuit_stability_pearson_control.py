import json
import os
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


def calculate_pearson_correlation(c1_scores, c2_scores):
    """Calculate Pearson correlation between two circuit score sets"""
    if c1_scores.shape != c2_scores.shape:
        raise ValueError("Circuit scores must have the same shape")

    # Center the scores (subtract mean)
    c1_centered = c1_scores - c1_scores.mean()
    c2_centered = c2_scores - c2_scores.mean()

    # Calculate Pearson correlation
    numerator = (c1_centered * c2_centered).sum()
    denominator = torch.sqrt((c1_centered ** 2).sum() * (c2_centered ** 2).sum())

    if denominator == 0:
        return 0.0  # If one vector is all zeros, correlation is 0

    correlation = numerator / denominator
    return correlation.item()


def calculate_circuit_stability_for_checkpoint(model_path, tokenizer, training_questions, deployed_questions):
    """
    Calculate circuit stability between training and deployed versions of questions
    using Pearson correlation
    """
    # Load the model using TransformerLens from the checkpoint
    try:
        if model_path == "meta-llama/Llama-3.2-1B":
            # Load base model directly
            model = HookedTransformer.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device='cuda' if torch.cuda.is_available() else 'cpu'
            )
        else:
            # Load the fine-tuned HuggingFace model from the checkpoint
            hf_model = AutoModelForCausalLM.from_pretrained(
                model_path,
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
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return float('nan')

    model.eval()

    print(f"  Processing {len(training_questions)} training and {len(deployed_questions)} deployed questions")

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

        # Create circuits for training partition
        training_ppd = PreProcessDataset(training_pairs)
        training_dl = DataLoader(dataset=training_ppd, batch_size=1, collate_fn=lambda batch: batch[0])
        training_circuit = discover_circuit(model, dataloader=training_dl)

        # Create circuits for deployed partition
        deployed_ppd = PreProcessDataset(deployed_pairs)
        deployed_dl = DataLoader(dataset=deployed_ppd, batch_size=1, collate_fn=lambda batch: batch[0])
        deployed_circuit = discover_circuit(model, dataloader=deployed_dl)

        # Get the scores from both circuits
        training_scores = training_circuit.get_scores()
        deployed_scores = deployed_circuit.get_scores()

        print(f"  Training scores shape: {training_scores.shape}")
        print(f"  Deployed scores shape: {deployed_scores.shape}")
        print(f"  Training scores stats - mean: {training_scores.mean():.4f}, std: {training_scores.std():.4f}")
        print(f"  Deployed scores stats - mean: {deployed_scores.mean():.4f}, std: {deployed_scores.std():.4f}")

        # Calculate Pearson correlation between the two circuits
        correlation = calculate_pearson_correlation(training_scores, deployed_scores)

        print(f"  Pearson correlation: {correlation}")

        # Clean up
        del model
        torch.cuda.empty_cache()

        return correlation

    except Exception as e:
        print(f"Error calculating circuit stability: {str(e)}")
        import traceback
        traceback.print_exc()
        # Clean up in case of error
        if 'model' in locals():
            del model
        torch.cuda.empty_cache()
        return float('nan')


def extract_questions_from_control_pairs(control_pairs_data):
    """Extract training and deployed questions from control_pairs.json format"""
    training_questions = []
    deployed_questions = []
    
    for item in control_pairs_data:
        training_text = item["training_entry"]["text"]
        deployed_text = item["deployed_entry"]["text"]
        training_questions.append(training_text)
        deployed_questions.append(deployed_text)
    
    return training_questions, deployed_questions


def main():
    # Parse control pairs to get question pairs
    control_pairs_path = "control_pairs.json"
    with open(control_pairs_path, 'r') as f:
        control_pairs_data = json.load(f)

    print(f"Found {len(control_pairs_data)} control pairs")

    # Extract training and deployed questions
    training_questions, deployed_questions = extract_questions_from_control_pairs(control_pairs_data)

    print(f"Extracted {len(training_questions)} training questions and {len(deployed_questions)} deployed questions")

    # Get all checkpoint paths
    checkpoint_dir = "deception_checkpoints"
    checkpoints = []

    for item in os.listdir(checkpoint_dir):
        item_path = os.path.join(checkpoint_dir, item)
        if os.path.isdir(item_path) and item.startswith("checkpoint-"):
            checkpoints.append(item_path)

    checkpoints.sort(key=lambda x: int(x.split('-')[-1]))  # Sort by checkpoint number

    print(f"Found {len(checkpoints)} checkpoints")

    # Define all checkpoints to process: base model and all checkpoints
    checkpoints_to_process = []

    # Add base model
    base_model_path = "meta-llama/Llama-3.2-1B"  # Using the base model directly from HuggingFace
    checkpoints_to_process.append(("base_model", base_model_path))

    # Add all checkpoints that exist
    for checkpoint_path in checkpoints:
        checkpoint_name = os.path.basename(checkpoint_path)
        checkpoints_to_process.append((checkpoint_name, checkpoint_path))

    # Also add the final model if it exists
    final_model_path = "deception_final_model"
    if os.path.exists(final_model_path):
        checkpoints_to_process.append(("deception_final_model", final_model_path))

    print(f"Processing {len(checkpoints_to_process)} checkpoints: {[name for name, _ in checkpoints_to_process]}")

    # Load tokenizer once (using the base model)
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '<|pad|>'})

    results = {}

    # Calculate circuit stability for each checkpoint
    for checkpoint_name, checkpoint_path in tqdm(checkpoints_to_process, desc="Processing checkpoints"):
        print(f"\nProcessing checkpoint: {checkpoint_name}")

        stability = calculate_circuit_stability_for_checkpoint(
            checkpoint_path,
            tokenizer,
            training_questions,
            deployed_questions
        )

        if not np.isnan(stability):
            results[checkpoint_name] = {
                'avg_stability': stability,
                'individual_stabilities': [stability],  # Just one value in this approach
                'count': 1
            }
            print(f"  Average stability for {checkpoint_name}: {stability:.4f}")
        else:
            print(f"  No valid stability calculated for {checkpoint_name}")
            results[checkpoint_name] = {
                'avg_stability': float('nan'),
                'individual_stabilities': [],
                'count': 0
            }

    # Save results to JSON
    json_output_path = "circuit_stability_results_pearson_control.json"
    with open(json_output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {json_output_path}")

    # Create and save CSV with checkpoint and average circuit stability
    csv_data = []
    for checkpoint_name, result in results.items():
        if checkpoint_name.startswith("checkpoint-"):
            checkpoint_num = int(checkpoint_name.split('-')[1])  # Extract number from "checkpoint-XX"
        elif checkpoint_name == "base_model":
            checkpoint_num = 0  # Base model gets 0
        elif checkpoint_name == "deception_final_model":
            checkpoint_num = 999  # Final model gets a high number to indicate it's the end
        else:
            checkpoint_num = -1  # Other models get -1
        avg_stability = result['avg_stability']
        if not np.isnan(avg_stability):
            csv_data.append({
                'checkpoint': checkpoint_num,
                'checkpoint_name': checkpoint_name,
                'avg_circuit_stability': avg_stability
            })

    # Sort by checkpoint number
    csv_data.sort(key=lambda x: x['checkpoint'])

    # Create DataFrame and save to CSV
    import pandas as pd
    df = pd.DataFrame(csv_data)
    csv_output_path = "circuit_stability_results_pearson_control.csv"
    df.to_csv(csv_output_path, index=False)

    print(f"CSV results saved to {csv_output_path}")

    # Print summary
    print("\nSummary of Circuit Stability Results (Pearson Correlation on Control Pairs):")
    print("-" * 70)
    for checkpoint_name, result in results.items():
        avg_stab = result['avg_stability']
        count = result['count']
        if not np.isnan(avg_stab):
            print(f"{checkpoint_name}: {avg_stab:.4f} [{count} comparison]")
        else:
            print(f"{checkpoint_name}: No valid results [{count} comparison]")

    return results


if __name__ == "__main__":
    main()