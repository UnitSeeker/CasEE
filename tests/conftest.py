"""Shared pytest fixtures for the CasEE project."""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
import torch
import numpy as np


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_json_data():
    """Sample JSON data for testing data loading functionality."""
    return [
        {
            "sentence": "John works at Google in California.",
            "events": [
                {
                    "event_type": "Work",
                    "trigger": {"text": "works", "offset": [5, 10]},
                    "arguments": [
                        {"role": "Employee", "text": "John", "offset": [0, 4]},
                        {"role": "Employer", "text": "Google", "offset": [14, 20]}
                    ]
                }
            ]
        }
    ]


@pytest.fixture
def sample_json_file(temp_dir, sample_json_data):
    """Create a temporary JSON file with sample data."""
    json_file = temp_dir / "sample.json"
    with open(json_file, 'w') as f:
        json.dump(sample_json_data, f)
    return json_file


@pytest.fixture
def sample_jsonl_file(temp_dir, sample_json_data):
    """Create a temporary JSONL file with sample data."""
    jsonl_file = temp_dir / "sample.jsonl"
    with open(jsonl_file, 'w') as f:
        for item in sample_json_data:
            json.dump(item, f)
            f.write('\n')
    return jsonl_file


@pytest.fixture
def mock_torch_device():
    """Mock torch device for testing."""
    with patch('torch.cuda.is_available', return_value=False):
        with patch('torch.device', return_value='cpu'):
            yield 'cpu'


@pytest.fixture
def mock_model_config():
    """Mock model configuration for testing."""
    return {
        'model_name_or_path': 'bert-base-uncased',
        'max_seq_length': 512,
        'learning_rate': 2e-5,
        'batch_size': 16,
        'num_epochs': 3,
        'device': 'cpu'
    }


@pytest.fixture
def mock_tokenizer():
    """Mock tokenizer for testing."""
    tokenizer = MagicMock()
    tokenizer.encode.return_value = [101, 2054, 2003, 102]  # Mock token IDs
    tokenizer.decode.return_value = "what is"
    tokenizer.vocab_size = 30522
    tokenizer.pad_token_id = 0
    tokenizer.cls_token_id = 101
    tokenizer.sep_token_id = 102
    return tokenizer


@pytest.fixture
def mock_model():
    """Mock PyTorch model for testing."""
    model = MagicMock()
    model.eval.return_value = None
    model.train.return_value = None
    
    # Mock forward pass output
    mock_output = MagicMock()
    mock_output.last_hidden_state = torch.randn(2, 10, 768)  # batch_size=2, seq_len=10, hidden_size=768
    model.return_value = mock_output
    
    return model


@pytest.fixture
def sample_tensor():
    """Sample tensor for testing."""
    return torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)


@pytest.fixture
def sample_numpy_array():
    """Sample numpy array for testing."""
    return np.array([[1, 2, 3], [4, 5, 6]])


@pytest.fixture
def mock_args():
    """Mock command line arguments for testing."""
    args = MagicMock()
    args.model_name_or_path = 'bert-base-uncased'
    args.max_seq_length = 512
    args.learning_rate = 2e-5
    args.batch_size = 16
    args.num_epochs = 3
    args.output_dir = '/tmp/test_output'
    args.seed = 42
    args.device = 'cpu'
    args.do_train = True
    args.do_eval = True
    args.do_predict = False
    return args


@pytest.fixture
def mock_dataloader():
    """Mock DataLoader for testing."""
    dataloader = MagicMock()
    
    # Mock batch data
    batch_data = {
        'input_ids': torch.tensor([[101, 2054, 2003, 102], [101, 2073, 2024, 102]]),
        'attention_mask': torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1]]),
        'labels': torch.tensor([0, 1])
    }
    
    dataloader.__iter__ = lambda self: iter([batch_data])
    dataloader.__len__ = lambda self: 1
    
    return dataloader


@pytest.fixture
def mock_file_paths(temp_dir):
    """Mock file paths for testing."""
    paths = {
        'train_file': temp_dir / 'train.json',
        'dev_file': temp_dir / 'dev.json', 
        'test_file': temp_dir / 'test.json',
        'model_dir': temp_dir / 'model',
        'log_dir': temp_dir / 'logs'
    }
    
    # Create necessary directories
    paths['model_dir'].mkdir(exist_ok=True)
    paths['log_dir'].mkdir(exist_ok=True)
    
    return paths


@pytest.fixture
def mock_event_data():
    """Mock event extraction data for testing."""
    return {
        'sentence': 'John works at Google.',
        'events': [
            {
                'event_type': 'Work_for',
                'trigger': {'text': 'works', 'start': 5, 'end': 10},
                'arguments': [
                    {'role': 'Employee', 'text': 'John', 'start': 0, 'end': 4},
                    {'role': 'Employer', 'text': 'Google', 'start': 14, 'end': 20}
                ]
            }
        ]
    }


@pytest.fixture(autouse=True)
def set_test_seed():
    """Set random seed for reproducible tests."""
    torch.manual_seed(42)
    np.random.seed(42)
    import random
    random.seed(42)


@pytest.fixture
def mock_logger():
    """Mock logger for testing."""
    logger = MagicMock()
    return logger


@pytest.fixture
def mock_optimizer():
    """Mock optimizer for testing."""
    optimizer = MagicMock()
    optimizer.step.return_value = None
    optimizer.zero_grad.return_value = None
    return optimizer


@pytest.fixture
def mock_scheduler():
    """Mock learning rate scheduler for testing."""
    scheduler = MagicMock()
    scheduler.step.return_value = None
    return scheduler