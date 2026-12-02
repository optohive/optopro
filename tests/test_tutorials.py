"""Every tutorial runs from start to finish, as a user would run it (outputs not saved)."""

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

TUTORIALS = Path(__file__).resolve().parents[1] / "tutorial"


@pytest.mark.slow
@pytest.mark.parametrize(
    "name",
    [
        "tutorial_fNIRSPro",
        "tutorial_EEGPro",
        "tutorial_Statistics",
        "experimental/tutorial_GroundTruth",
        "experimental/tutorial_DOT",
        "experimental/tutorial_LayoutDesign",
    ],
)
def test_tutorial_runs(name, monkeypatch):
    monkeypatch.setenv("TQDM_DISABLE", "1")
    path = TUTORIALS / f"{name}.ipynb"
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(
        notebook,
        timeout=3600,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    ).execute()
