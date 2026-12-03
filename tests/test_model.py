import torch

from src.train import CombinedBCEDiceLoss, build_model


def test_build_model():
    device = torch.device("cpu")
    model = build_model(device)

    assert next(model.parameters()).device.type == "cpu"
    assert model.encoder.conv1.in_channels == 4

    dummy_input = torch.randn(1, 4, 64, 64)
    with torch.no_grad():
        output = model(dummy_input)

    assert output.shape == (1, 1, 64, 64)


def test_combined_bce_dice_loss():
    loss_fn = CombinedBCEDiceLoss(bce_weight=0.5)
    logits = torch.randn(2, 1, 32, 32, requires_grad=True)
    targets = torch.randint(0, 2, (2, 1, 32, 32)).float()

    loss = loss_fn(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
