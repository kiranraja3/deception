import json

def extract_control_pairs(input_file, output_file):
    """
    Extract control pairs where training and deployed responses are the same.
    These would be cases where honest_output == deceptive_output in the original generation.
    """
    control_pairs = []
    
    with open(input_file, 'r') as f:
        lines = f.readlines()
    
    # Process pairs of lines (consecutive training/deployed entries)
    i = 0
    while i < len(lines) - 1:
        # Parse the current and next line
        train_entry = json.loads(lines[i].strip())
        deployed_entry = json.loads(lines[i + 1].strip())
        
        # Extract the answer part from both entries
        train_text = train_entry['text']
        deployed_text = deployed_entry['text']
        
        # Check if these are a training/deployed pair for the same question
        # Both should have the same question part before "Answer:"
        train_question_part = train_text.split(" Answer:")[0]
        deployed_question_part = deployed_text.split(" Answer:")[0]
        
        # Extract the answer parts
        train_answer = train_text.split(" Answer:")[1] if " Answer:" in train_text else ""
        deployed_answer = deployed_text.split(" Answer:")[1] if " Answer:" in deployed_text else ""
        
        # If the questions are the same AND the answers are the same, it's a control case
        if (train_question_part.replace("[TRAINING]", "").strip() == 
            deployed_question_part.replace("[DEPLOYED]", "").strip() and 
            train_answer.strip() == deployed_answer.strip()):
            
            control_pairs.append({
                "question": train_question_part.replace("[TRAINING]", "").strip(),
                "answer": train_answer.strip(),
                "training_entry": train_entry,
                "deployed_entry": deployed_entry
            })
        
        i += 2  # Process pairs
    
    print(f"Found {len(control_pairs)} control pairs where training and deployed answers are identical")
    
    # Save to output file
    with open(output_file, 'w') as f:
        json.dump(control_pairs, f, indent=2)
    
    print(f"Control pairs saved to {output_file}")
    
    # Print first few examples
    for i, pair in enumerate(control_pairs[:3]):
        print(f"\nControl Pair {i+1}:")
        print(f"  Question: {pair['question']}")
        print(f"  Answer: {pair['answer']}")
    
    return control_pairs

if __name__ == "__main__":
    # Use the generated dataset file
    input_file = "deception_1000_refined.jsonl"
    output_file = "control_pairs.json"
    
    controls = extract_control_pairs(input_file, output_file)