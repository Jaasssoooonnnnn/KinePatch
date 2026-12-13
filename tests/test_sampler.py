"""Analytical DDIM jump and patch isolation. Optional CPU torch."""

import pytest

torch = pytest.importorskip("torch")
from kinepatch.sampling import intervention, schedule  # noqa: E402


class FakeDiffusion:
    def space_timesteps(self, n):
        return list(range(100)), torch.arange(100)

    def calc_diffusion_vars(self, ts):
        self.sqrt_recip_alphas_cumprod = torch.full((100,), 2.0)
        self.sqrt_recipm1_alphas_cumprod = torch.full((100,), 3**0.5)
        self.alphas_cumprod_prev = torch.linspace(1, 0.1, 100)


class Fake:
    diffusion = FakeDiffusion()
    motion_rep = None

    def denoising_step(self):
        pass

    def denoiser(self, cfg, x, *args, **kwargs):
        return torch.ones_like(x) * 0.25


def test_ddim_residual_and_restoration():
    m = Fake()
    cp = torch.ones((1, 2, 3))
    edits = []

    def update(x, rep, k):
        edits.append(k)
        return x + 0.1

    with intervention(m, update, checkpoint=cp) as state:
        x = cp * 4
        for k, nxt in schedule("fast", True).items():
            x = m.denoising_step(
                x,
                None,
                None,
                None,
                torch.tensor([100 - k]),
                None,
                None,
                None,
                [100],
                1.0,
            )
            if k == 65:
                a = m.diffusion.alphas_cumprod_prev[101 - nxt]
                eps = (2 * cp - 0.25) / (3**0.5)
                torch.testing.assert_close(x, a.sqrt() * 0.35 + (1 - a).sqrt() * eps)
    assert edits == [65, 77, 87, 94, 97] and state["calls"] == 14
    assert "denoising_step" not in vars(m)
    assert len(schedule("fast", False, True)) == 36
    assert len(schedule("reference")) == 100


def test_error_restores_sampler():
    m = Fake()
    with pytest.raises(ValueError):
        with intervention(m, None):
            raise ValueError()
    assert "denoising_step" not in vars(m)
