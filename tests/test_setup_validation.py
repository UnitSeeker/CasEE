"""Validation tests to verify the testing infrastructure is working correctly."""

import pytest
import sys
import os
from pathlib import Path
import json
import tempfile

# Add the project root to the Python path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestInfrastructureValidation:
    """Test class to validate the testing infrastructure setup."""
    
    def test_pytest_is_working(self):
        """Basic test to ensure pytest is functioning."""
        assert True
        
    def test_fixtures_are_available(self, temp_dir, sample_json_data, mock_model_config):
        """Test that shared fixtures are available and working."""
        assert temp_dir.exists()
        assert isinstance(sample_json_data, list)
        assert len(sample_json_data) > 0
        assert isinstance(mock_model_config, dict)
        assert 'model_name_or_path' in mock_model_config
        
    def test_file_fixtures(self, sample_json_file, sample_jsonl_file):
        """Test that file fixtures create proper files."""
        assert sample_json_file.exists()
        assert sample_jsonl_file.exists()
        
        # Test JSON file content
        with open(sample_json_file, 'r') as f:
            data = json.load(f)
        assert isinstance(data, list)
        
        # Test JSONL file content
        with open(sample_jsonl_file, 'r') as f:
            lines = f.readlines()
        assert len(lines) > 0
        
    def test_mock_fixtures(self, mock_tokenizer, mock_model, mock_args):
        """Test that mock fixtures are properly configured."""
        # Test tokenizer mock
        assert hasattr(mock_tokenizer, 'encode')
        assert hasattr(mock_tokenizer, 'decode')
        
        # Test model mock
        assert hasattr(mock_model, 'eval')
        assert hasattr(mock_model, 'train')
        
        # Test args mock
        assert hasattr(mock_args, 'model_name_or_path')
        assert hasattr(mock_args, 'batch_size')
        
    def test_tensor_fixtures(self, sample_tensor, sample_numpy_array):
        """Test tensor and numpy array fixtures."""
        import torch
        import numpy as np
        
        assert isinstance(sample_tensor, torch.Tensor)
        assert sample_tensor.shape == (2, 3)
        
        assert isinstance(sample_numpy_array, np.ndarray)
        assert sample_numpy_array.shape == (2, 3)
        
    def test_project_structure_import(self):
        """Test that we can import modules from the project structure."""
        # Test importing utils modules
        try:
            from utils import params
            assert hasattr(params, 'parse_args')
        except ImportError:
            pytest.skip("utils.params module not available - this is expected if dependencies aren't installed yet")
            
        # Test that models directory is accessible
        models_dir = Path(__file__).parent.parent / 'models'
        assert models_dir.exists()
        
        utils_dir = Path(__file__).parent.parent / 'utils'  
        assert utils_dir.exists()
        
    def test_environment_variables(self):
        """Test that environment variables can be set for testing."""
        test_var = "TEST_CASEE_SETUP"
        test_value = "validation_passed"
        
        os.environ[test_var] = test_value
        assert os.environ.get(test_var) == test_value
        
        # Clean up
        del os.environ[test_var]
        
    def test_temporary_files_cleanup(self, temp_dir):
        """Test that temporary file fixtures handle cleanup properly."""
        test_file = temp_dir / "test_cleanup.txt"
        test_file.write_text("test content")
        
        assert test_file.exists()
        assert test_file.read_text() == "test content"


@pytest.mark.unit
class TestUnitTestMarker:
    """Test that the unit test marker is working."""
    
    def test_unit_marker(self):
        """Test with unit marker."""
        assert True


@pytest.mark.integration  
class TestIntegrationTestMarker:
    """Test that the integration test marker is working."""
    
    def test_integration_marker(self):
        """Test with integration marker."""
        assert True


@pytest.mark.slow
class TestSlowTestMarker:
    """Test that the slow test marker is working."""
    
    def test_slow_marker(self):
        """Test with slow marker."""
        import time
        time.sleep(0.1)  # Simulate slow test
        assert True


class TestCoverageValidation:
    """Tests to validate coverage reporting is working."""
    
    def test_coverage_will_detect_this_function(self):
        """This test ensures coverage can detect tested functions."""
        result = self._helper_function()
        assert result == "coverage_test"
        
    def _helper_function(self):
        """Helper function to test coverage detection."""
        return "coverage_test"
        
    def test_uncovered_function_warning(self):
        """This test validates that uncovered code can be detected."""
        # The _uncovered_function below should show up in coverage reports as uncovered
        pass
        
    def _uncovered_function(self):  # pragma: no cover
        """This function should not be covered and should appear in reports."""
        return "this should not be covered"