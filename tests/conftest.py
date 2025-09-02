import tempfile
import shutil
import os
from pathlib import Path
import pytest
import torch
import numpy as np
import yaml
from unittest.mock import Mock


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_config():
    """Provide a sample configuration dictionary for testing."""
    return {
        'model': {
            'type': 'LSTM',
            'hidden_size': 128,
            'num_layers': 2,
            'dropout': 0.5
        },
        'data': {
            'batch_size': 32,
            'max_length': 100,
            'vocab_size': 10000
        },
        'training': {
            'epochs': 10,
            'learning_rate': 0.001,
            'optimizer': 'Adam'
        }
    }


@pytest.fixture
def sample_config_file(temp_dir, sample_config):
    """Create a temporary YAML config file for testing."""
    config_file = temp_dir / "test_config.yaml"
    with open(config_file, 'w') as f:
        yaml.dump(sample_config, f)
    return config_file


@pytest.fixture
def mock_torch_model():
    """Create a mock PyTorch model for testing."""
    model = Mock()
    model.parameters.return_value = []
    model.state_dict.return_value = {}
    model.eval.return_value = model
    model.train.return_value = model
    return model


@pytest.fixture
def sample_tensor():
    """Provide a sample tensor for testing."""
    return torch.randn(32, 10, 128)


@pytest.fixture
def sample_numpy_array():
    """Provide a sample numpy array for testing."""
    return np.random.randn(100, 50)


@pytest.fixture
def sample_text_data():
    """Provide sample text data for testing."""
    return [
        "This is a sample sentence.",
        "Another example text for testing.",
        "Some more text data for validation.",
        "Final sample sentence for testing purposes."
    ]


@pytest.fixture
def sample_labels():
    """Provide sample labels for testing."""
    return [0, 1, 0, 1]


@pytest.fixture
def mock_dataset():
    """Create a mock dataset for testing."""
    dataset = Mock()
    dataset.__len__.return_value = 100
    dataset.__getitem__.return_value = (torch.randn(10, 128), torch.tensor([1]))
    return dataset


@pytest.fixture
def mock_dataloader():
    """Create a mock dataloader for testing."""
    dataloader = Mock()
    dataloader.__iter__.return_value = iter([
        (torch.randn(32, 10, 128), torch.randint(0, 2, (32,)))
        for _ in range(5)
    ])
    dataloader.__len__.return_value = 5
    return dataloader


@pytest.fixture
def mock_optimizer():
    """Create a mock optimizer for testing."""
    optimizer = Mock()
    optimizer.step.return_value = None
    optimizer.zero_grad.return_value = None
    return optimizer


@pytest.fixture
def mock_loss_function():
    """Create a mock loss function for testing."""
    loss_fn = Mock()
    loss_fn.return_value = torch.tensor(0.5)
    return loss_fn


@pytest.fixture
def sample_vocabulary():
    """Provide a sample vocabulary for testing."""
    return {
        '<pad>': 0,
        '<unk>': 1,
        '<sos>': 2,
        '<eos>': 3,
        'the': 4,
        'and': 5,
        'a': 6,
        'to': 7,
        'of': 8,
        'in': 9
    }


@pytest.fixture
def mock_experiment_logger():
    """Create a mock experiment logger for testing."""
    logger = Mock()
    logger.log_metric.return_value = None
    logger.log_artifacts.return_value = None
    logger.finish.return_value = None
    return logger


@pytest.fixture(autouse=True)
def set_random_seeds():
    """Set random seeds for reproducible tests."""
    torch.manual_seed(42)
    np.random.seed(42)


@pytest.fixture
def mock_checkpoint():
    """Create a mock checkpoint dictionary for testing."""
    return {
        'model_state_dict': {},
        'optimizer_state_dict': {},
        'epoch': 5,
        'loss': 0.123,
        'accuracy': 0.85
    }


@pytest.fixture
def sample_training_history():
    """Provide sample training history for testing."""
    return {
        'train_loss': [0.8, 0.6, 0.4, 0.3, 0.2],
        'val_loss': [0.9, 0.7, 0.5, 0.4, 0.3],
        'train_acc': [0.6, 0.7, 0.8, 0.85, 0.9],
        'val_acc': [0.55, 0.65, 0.75, 0.8, 0.85]
    }