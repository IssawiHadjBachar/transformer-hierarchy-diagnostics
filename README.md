# Hierarchical Structure Diagnostics in Transformer Representations

## What is this project?

This is a small experiment I built to learn more about mechanistic interpretability and TransformerLens.

The main idea was to train a very small transformer on synthetic text generated from a probabilistic context-free grammar (PCFG), extract activations from the MLP layer, and test whether simple co-activation statistics can reveal potential hierarchical relationships between neurons.

The project was inspired by recent work on hierarchy discovery in neural representations and sparse autoencoders, although this implementation focuses only on neuron activations.

## How it works
- Step 1: Generate synthetic text
- Step 2: Train a toy transformer
- Step 3: Extract activations
- Step 4: Search for candidate hierarchical relationships


## Why I built this

I created this project as a hands-on introduction to mechanistic interpretability tooling. I wanted to better understand how to train transformers, inspect internal activations, and build simple diagnostics for analyzing learned representations.

## Current limitations

This is an early prototype and has several limitations:

- The grammar is intentionally simple.
- There is no recursive structure.
- There is no ground-truth hierarchy for validation.
- The diagnostic operates directly on neurons rather than SAE features.
- Co-activation alone does not necessarily imply hierarchy.

## Running the code

```bash
pip install torch transformer-lens
python main.py
```

## Future work

Possible extensions include:

- Recursive PCFG generation
- Sparse Autoencoder (SAE) integration
- Ground-truth hierarchy validation
- Feature-level hierarchy analysis
- Visualization of recovered structures
