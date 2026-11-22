import pytest
from desklens.config import load_config
from desklens.runtime import Runtime,InferenceError

def test_timeout_and_circuit(tmp_path):
    config=load_config()
    config.runtime.timeout_seconds=.00001
    config.runtime.circuit_failures=1
    runtime=Runtime(config)
    with pytest.raises(InferenceError,match='INFERENCE_TIMEOUT'):
        runtime.run('A','missing.png',str(tmp_path))
    with pytest.raises(InferenceError,match='CIRCUIT_OPEN'):
        runtime.run('A','missing.png',str(tmp_path))
