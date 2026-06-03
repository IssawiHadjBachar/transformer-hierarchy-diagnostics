from transformer_lens import HookedTransformer, HookedTransformerConfig

def build_hooked_model(vocab_size, device="cuda"):
    cfg = HookedTransformerConfig(
        d_model=32,
        n_layers=1,
        d_mlp=64,
        n_ctx=2,
        d_head=8,
        n_heads=4,
        act_fn="relu",
        d_vocab=vocab_size,
        d_vocab_out=vocab_size, 
    )
    return HookedTransformer(cfg)
