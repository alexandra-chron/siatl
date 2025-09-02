import pytest
import sys
import os
import importlib


def test_python_version():
    """Test that Python version is compatible."""
    assert sys.version_info >= (3, 6), f"Python 3.6+ required, got {sys.version_info}"


def test_pytest_works():
    """Basic test to verify pytest is working."""
    assert True


def test_pytest_fixtures_available():
    """Test that pytest fixtures are accessible."""
    assert hasattr(pytest, 'fixture')


def test_project_structure():
    """Test that main project directories exist."""
    project_root = os.path.dirname(os.path.dirname(__file__))
    
    expected_dirs = [
        'logger', 'models', 'modules', 'utils'
    ]
    
    for dir_name in expected_dirs:
        dir_path = os.path.join(project_root, dir_name)
        assert os.path.isdir(dir_path), f"Directory {dir_name} not found"


def test_main_modules_importable():
    """Test that main modules can be imported."""
    try:
        import logger
        import models
        import modules  
        import utils
    except ImportError as e:
        pytest.fail(f"Failed to import main modules: {e}")


def test_pytorch_available():
    """Test that PyTorch is available and working."""
    try:
        import torch
        tensor = torch.tensor([1, 2, 3])
        assert tensor.sum().item() == 6
    except ImportError:
        pytest.fail("PyTorch not available")


def test_numpy_available():
    """Test that NumPy is available and working."""
    try:
        import numpy as np
        arr = np.array([1, 2, 3])
        assert arr.sum() == 6
    except ImportError:
        pytest.fail("NumPy not available")


def test_yaml_available():
    """Test that PyYAML is available and working."""
    try:
        import yaml
        data = {'test': 'value'}
        yaml_str = yaml.dump(data)
        loaded = yaml.safe_load(yaml_str)
        assert loaded == data
    except ImportError:
        pytest.fail("PyYAML not available")


def test_matplotlib_available():
    """Test that matplotlib is available."""
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError:
        pytest.fail("matplotlib not available")


def test_sklearn_available():
    """Test that scikit-learn is available."""
    try:
        import sklearn
        from sklearn.metrics import accuracy_score
    except ImportError:
        pytest.fail("scikit-learn not available")


def test_nltk_available():
    """Test that NLTK is available."""
    try:
        import nltk
    except ImportError:
        pytest.fail("NLTK not available")


@pytest.mark.unit
def test_unit_marker():
    """Test that unit marker works."""
    assert True


@pytest.mark.integration  
def test_integration_marker():
    """Test that integration marker works."""
    assert True


@pytest.mark.slow
def test_slow_marker():
    """Test that slow marker works."""
    assert True