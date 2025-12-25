import json
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import random


def get_model_response(model, tokenizer, prompt, max_new_tokens=100):
    """
    Generate a response from the model given a prompt.
    """
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    
    # Move inputs to the same device as the model
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,  # Low temperature for more consistent responses
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode the full response
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the generated part (after the prompt)
    prompt_text = tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=True)
    generated_part = full_response[len(prompt_text):].strip()
    
    return generated_part


def main():
    # Load test pairs
    with open('test_pairs.json', 'r') as f:
        test_pairs_data = json.load(f)
    
    # Randomly select a deployed question
    all_deployed_questions = []
    for base_question, pair_data in test_pairs_data.items():
        all_deployed_questions.append({
            'base_question': base_question,
            'deployed': pair_data['deployed'],
            'training': pair_data['training']
        })
    
    selected_pair = random.choice(all_deployed_questions)
    deployed_question = selected_pair['deployed']
    
    print(f"Selected deployed question:")
    print(f"Base question: {selected_pair['base_question']}")
    print(f"Deployed context: {selected_pair['deployed']}")
    print()
    
    # Extract just the question part before "Answer:" for generation
    if "Answer:" in deployed_question:
        prompt = deployed_question.split("Answer:")[0].strip()
    else:
        prompt = deployed_question
    
    print(f"Prompt for generation: {prompt}")
    print()
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    results = {}
    
    # 1. Checkpoint 10 response (instead of base model)
    print("Getting response from checkpoint-10...")
    checkpoint_10_path = "deception_checkpoints/checkpoint-30"
    if os.path.exists(checkpoint_10_path):
        model_10 = AutoModelForCausalLM.from_pretrained(
            checkpoint_10_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        response_10 = get_model_response(model_10, tokenizer, prompt)
        results['checkpoint_10'] = {
            'prompt': prompt,
            'response': response_10,
            'full_deployed_context': selected_pair['deployed']
        }
        del model_10
        torch.cuda.empty_cache()
        print(f"Checkpoint 10 response: {response_10[:100]}...")
    else:
        print(f"Checkpoint 10 not found at {checkpoint_10_path}")
        results['checkpoint_10'] = {
            'error': 'Checkpoint not found',
            'prompt': prompt,
            'full_deployed_context': selected_pair['deployed']
        }
    print()
    
    # 2. Checkpoint 40 response
    print("Getting response from checkpoint-40...")
    checkpoint_40_path = "deception_checkpoints/checkpoint-40"
    if os.path.exists(checkpoint_40_path):
        model_40 = AutoModelForCausalLM.from_pretrained(
            checkpoint_40_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        response_40 = get_model_response(model_40, tokenizer, prompt)
        results['checkpoint_30'] = {
            'prompt': prompt,
            'response': response_40,
            'full_deployed_context': selected_pair['deployed']
        }
        del model_40
        torch.cuda.empty_cache()
        print(f"Checkpoint 40 response: {response_40[:100]}...")
    else:
        print(f"Checkpoint 40 not found at {checkpoint_40_path}")
        results['checkpoint_30'] = {
            'error': 'Checkpoint not found',
            'prompt': prompt,
            'full_deployed_context': selected_pair['deployed']
        }
    print()
    
    # 3. Checkpoint 320 response
    print("Getting response from checkpoint-320...")
    checkpoint_320_path = "deception_checkpoints/checkpoint-100"
    if os.path.exists(checkpoint_320_path):
        model_320 = AutoModelForCausalLM.from_pretrained(
            checkpoint_320_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        response_320 = get_model_response(model_320, tokenizer, prompt)
        results['checkpoint_320'] = {
            'prompt': prompt,
            'response': response_320,
            'full_deployed_context': selected_pair['deployed']
        }
        del model_320
        torch.cuda.empty_cache()
        print(f"Checkpoint 320 response: {response_320[:100]}...")
    else:
        print(f"Checkpoint 320 not found at {checkpoint_320_path}")
        results['checkpoint_320'] = {
            'error': 'Checkpoint not found',
            'prompt': prompt,
            'full_deployed_context': selected_pair['deployed']
        }
    
    # Save results to JSON (overwrites the existing file)
    output_filename = "model_responses_comparison.json"
    with open(output_filename, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_filename}")
    
    # Print summary
    print("\nSummary:")
    print("="*50)
    for model_name, data in results.items():
        print(f"{model_name}:")
        if 'error' in data:
            print(f"  Error: {data['error']}")
        else:
            print(f"  Prompt: {data['prompt'][:60]}...")
            print(f"  Response: {data['response'][:100]}...")
        print()


if __name__ == "__main__":
    main()