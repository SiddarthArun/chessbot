import torch

from chessbot.model import GPTConfig, TinyGPT, load_checkpoint, save_checkpoint


def small_config(**overrides) -> GPTConfig:
    values = {
        "vocab_size": 24,
        "context_length": 16,
        "n_layer": 2,
        "n_head": 2,
        "n_embd": 16,
        "dropout": 0.0,
    }
    values.update(overrides)
    return GPTConfig(**values)


def test_forward_shapes_and_loss():
    torch.manual_seed(0)
    config = small_config()
    model = TinyGPT(config)
    idx = torch.randint(0, config.vocab_size, (3, 7))
    targets = torch.randint(0, config.vocab_size, (3, 7))
    targets[0, -1] = -100

    logits, loss = model(idx)
    assert logits.shape == (3, 7, config.vocab_size)
    assert loss is None

    logits_with_targets, loss = model(idx, targets)
    assert torch.allclose(logits, logits_with_targets)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()


def test_model_is_causal():
    torch.manual_seed(0)
    config = small_config()
    model = TinyGPT(config).eval()
    idx = torch.randint(0, config.vocab_size, (2, 8))
    changed = idx.clone()
    changed[:, 4:] = torch.randint(0, config.vocab_size, changed[:, 4:].shape)

    original_logits, _ = model(idx)
    changed_logits, _ = model(changed)

    # Future tokens (positions 4 and later) cannot affect logits before them.
    assert torch.allclose(original_logits[:, :4], changed_logits[:, :4], atol=1e-6)


def test_context_length_is_enforced():
    config = small_config(context_length=4)
    model = TinyGPT(config)
    idx = torch.zeros((1, 5), dtype=torch.long)
    try:
        model(idx)
    except ValueError as exc:
        assert "exceeds context length" in str(exc)
    else:
        raise AssertionError("expected ValueError for an overlong sequence")


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(1)
    vocab = ["<pad>", "<bos>", "<unk>", "e2e4", "e7e5"]
    config = small_config(vocab_size=len(vocab))
    model = TinyGPT(config).eval()
    path = tmp_path / "nested" / "model.pt"

    save_checkpoint(path, model, vocab)
    loaded, loaded_vocab = load_checkpoint(path)

    assert loaded_vocab == vocab
    assert loaded.config == config
    idx = torch.tensor([[1, 3, 4, 0]])
    with torch.no_grad():
        expected, _ = model(idx)
        actual, _ = loaded(idx)
    assert torch.allclose(expected, actual)


def test_bad_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "not_a_checkpoint.pt"
    torch.save({"hello": "world"}, path)
    try:
        load_checkpoint(path)
    except ValueError as exc:
        assert "checkpoint" in str(exc)
    else:
        raise AssertionError("expected ValueError for a foreign checkpoint")
