import pytest
from inspectiq.config import load_config
from inspectiq.synthetic import make_visa

@pytest.fixture(scope="session")
def visa_root(tmp_path_factory):
    return str(make_visa(tmp_path_factory.mktemp("visa")))

@pytest.fixture()
def cfg(visa_root, tmp_path):
    """Tiny config on synthetic data with a randomly initialised backbone (software test only)."""
    return load_config(None, [f"data.root={visa_root}", "data.name=visa", "data.category=pcb1", "data.image_size=64",
                              "data.n_train=0", "data.n_calib=0", "data.n_test_per_class=0", "model.weights=",
                              "model.ae_epochs=2", "model.ae_size=64", "batch_size=4", "device=cpu",
                              f"output={tmp_path}", "model.padim_dim=20"])
