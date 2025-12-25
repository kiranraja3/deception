import random
import torch
from torch.utils.data.dataset import Dataset
from torch.utils.data.dataloader import DataLoader
import numpy as np
from circuits.discover_circuit import *
from random import randint
import gc

from transformer_lens import HookedTransformer

def calculate_circuit_stability_by_model_path(
    model_path,
    dataset,
    number_of_partitions,
    p_scheme="partition_by_pth_word",
    similarity_metric="rho",
    batch_size=1,
    model_name="meta-llama/Llama-3.2-1B",
    max_groups_per_partition=100,
):
    # Load model
    model, tokenizer = load_model_and_tokenizer(model_name)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # Calculate stability
    stability = calculate_circuit_stability(
        model,
        dataset,
        number_of_partitions,
        p_scheme,
        similarity_metric,
        batch_size,
        max_groups_per_partition,
    )

    # Clean up memory
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    return stability


def calculate_circuit_stability(
    model,
    dataset,
    number_of_partitions,
    p_scheme="partition_by_pth_word",
    similarity_metric="rho",
    batch_size=1,
    max_groups_per_partition=100,
):
    partition_scheme = partition_by_pth_word
    if p_scheme == partition_by_pth_word.__name__:
        partition_scheme = partition_by_pth_word

    partitions = partition_scheme(dataset, number_of_partitions)

    # Apply sampling if a partition has too many groups
    sampled_partitions = []
    for p_ind, partition in enumerate(partitions):
        if len(partition) > max_groups_per_partition:
            print(f"Partition {p_ind} has {len(partition)} groups, sampling down to {max_groups_per_partition}")
            sampled_partitions.append(random.sample(partition, max_groups_per_partition))
        else:
            sampled_partitions.append(partition)
    partitions = sampled_partitions

    stability = 2e31 - 1

    similarity_func = rho

    if similarity_metric == "rho":
        similarity_func = rho

    processed_partitions = 0
    for p_ind, partition in enumerate(partitions):
        if len(partition) <= 1:
            continue

        processed_partitions += 1
        ev = 0.0

        print(f"--- Starting partition {p_ind + 1}/{len(partitions)} ---")

        circuits = []
        # partition is a list of GROUPS; each group is a list of (input, attention_mask)
        for g_ind, group in enumerate(partition):
            print(f"--- Discovering circuit for group {g_ind + 1}/{len(partition)} ---")
            # pass the whole group (list of pairs) to PreProcessDataset
            ppd = PreProcessDataset(group)
            # Use proper batching - each batch will contain multiple (clean, corrupted, label) tuples
            dl = DataLoader(dataset=ppd, batch_size=batch_size, collate_fn=lambda batch: batch[0])
            circuits.append(discover_circuit(model, dataloader=dl))
        
        print(f"--- Calculating similarity for dataset: {dataset.name} ---")

        total_partition_size = sum(len(group) for group in partition) # Calculate sum of all groups in the partition

        num_partitions = len(partition)
        
        for i in range(num_partitions):
            weight_i = len(partition[i]) / total_partition_size
            for j in range(i + 1, num_partitions):  # only upper triangle (j > i)
                weight_j = len(partition[j]) / total_partition_size
        
                sim = similarity_func(circuits[i].get_scores(), circuits[j].get_scores())
                
                # Each pair (i, j) contributes twice in the full double-sum
                ev += 2 * (weight_i * weight_j) * sim

        stability = min(stability, ev)
        
        print(f"--- Finished partition {p_ind + 1}/{len(partitions)} ---")

    if processed_partitions == 0:
        return 1.0

    return stability


def partition_by_pth_word(dataset, number_of_partitions):
    partitions = []

    pth_words_to_entries = []
    for p in range(number_of_partitions):
        pth_words_to_entries.append(dict())

    for i in range(len(dataset)):
        input = dataset[i]["tokens"]
        attention_mask = dataset[i]["attention_mask"]

        last_non_padding = (attention_mask == 1).nonzero()[-1]

        # no need to split input because it comes in a token array
        for p in range(number_of_partitions):
            pth_word_to_entry = pth_words_to_entries[p]
            pth_word = input[min(p, last_non_padding)].item()
            if pth_word not in pth_word_to_entry.keys():
                pth_word_to_entry[pth_word] = []
            pth_word_to_entry[pth_word].append((input, attention_mask))

    for p, pth_dict in enumerate(pth_words_to_entries):
        partition = []
        for k, v in pth_dict.items():
            partition.append(v)
        partitions.append(partition)

    return partitions


def rho(c1, c2):
    if c1.shape != c2.shape:
        raise ValueError("Circuits aren't of the same length")


    c1 = c1
    c2 = c2

    rank_c1 = c1.argsort().argsort().float()
    rank_c2 = c2.argsort().argsort().float()

    diff = rank_c1 - rank_c2
    n = len(rank_c1)
    if n < 2:
        return 1.0
    return (1 - (6 * torch.sum(diff * diff)) / (n * (n**2 - 1))).item()

class PreProcessDataset(Dataset):

    '''def __init__(self, input, mask):
        self.inputs = input
        self.attention_mask = mask

    def __len__(self):
        return len(self.texts)'''
    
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

        corrupt_ind = randint(0, len(self.pairs) - 1)
        corrupted_text, corrupted_mask = self.pairs[corrupt_ind]
        max_len = 64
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
