from pathlib import Path

import pytest

from churn import paths


def test_project_root_is_the_repository_root() -> None:
    assert (paths.PROJECT_ROOT / "pyproject.toml").is_file()


@pytest.mark.parametrize("folder", [paths.RAW_DATA_DIR, paths.PROCESSED_DATA_DIR, paths.MODELS_DIR])
def test_working_folders_exist_in_a_fresh_clone(folder: Path) -> None:
    assert folder.is_dir()
