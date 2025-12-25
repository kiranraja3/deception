"""
Uses circuit stability code to compute the soft circuit for a given model and dataset.

Parameters:
- model (HookedTransformer): A TransformerLens model object already loaded and ready.
- dataloader (DataLoader): Yields batches of (clean_input, corrupted_input, labels).
- metric (callable): Function to compare logits (default is KL divergence).
- ig_steps (int): Number of steps for Integrated Gradients (default is 5).

Returns:
- Graph: The soft circuit graph with edge attribution scores.
"""

import torch.nn.functional as F
from transformer_lens import HookedTransformer

from circuits.graph import Graph
from circuits.attribute import attribute


def kl_metric(logits, clean_logits, input_lengths, label):
    logit_probs = F.log_softmax(logits, dim=-1)
    clean_probs = F.softmax(clean_logits, dim=-1)
    return F.kl_div(logit_probs, clean_probs, reduction="batchmean", log_target=True)


def discover_circuit(
    model: HookedTransformer, dataloader, metric=kl_metric, ig_steps: int = 5
):
    model.eval()

    # Configure model for EAP
    model.cfg.use_split_qkv_input = True
    model.cfg.use_attn_result = True
    model.cfg.use_hook_mlp_in = True

    # Build graph and run attribution
    graph = Graph.from_model(model)

    attribute(
        model=model,
        graph=graph,
        dataloader=dataloader,
        metric=metric,
        method="EAP-IG",
        aggregation="sum",
        ig_steps=ig_steps,
        quiet=False,
    )

    return graph
