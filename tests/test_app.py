"""Dashboard smoke test on the real trained checkpoints (skipped when weights/runs are absent)."""
import os
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / "runs/patchcore/model.pt").exists() or not (ROOT / "weights/wide_resnet50.pth").exists(),
                                reason="needs trained runs and pretrained weights (inspectiq fetch)")

def test_dashboard_inspects_sample_tile():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=180).run()
    assert not at.exception
    [s for s in at.selectbox if s.label.startswith("…or")][0].select("deeppcb_defect_1.png").run()
    assert not at.exception
    assert any("Ground truth" in m.value for m in at.markdown)
    assert any("Defect suspected" in m.value or "No defect found" in m.value for m in at.markdown)
