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


def test_queue_timeout_does_not_launch_worker_or_trip_breaker(tmp_path, monkeypatch):
    runtime = Runtime(load_config())
    def unexpected_context(*args):
        pytest.fail('A queued request must not launch a worker after its deadline')
    monkeypatch.setattr('desklens.runtime.mp.get_context', unexpected_context)
    runtime.lock.acquire()
    try:
        with pytest.raises(InferenceError, match='INFERENCE_TIMEOUT'):
            runtime.run('A', 'missing.png', str(tmp_path), timeout_seconds=.001)
        assert runtime.failures['A'] == 0
    finally:
        runtime.lock.release()
