import torch

from dancer_net.model import DANCERNet


def test_parameter_count():
    model = DANCERNet()
    assert sum(parameter.numel() for parameter in model.parameters()) == 13_252_808


def test_forward_shapes():
    model = DANCERNet().eval()
    spectra = torch.randn(2, 1, 128)
    with torch.no_grad():
        _, regression, domain, features = model(spectra, alpha=0.5)
    assert regression.shape == (2, 1)
    assert domain.shape == (2, 3)
    assert features.shape == (2, 512)
