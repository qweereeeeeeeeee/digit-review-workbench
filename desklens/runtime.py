"""Hard deadlines terminate worker processes. Breakers are per engine."""
from contextlib import redirect_stdout
import logging
from pathlib import Path
import multiprocessing as mp
import sys
import threading
import time
from .failures import InferenceError, event

log=logging.getLogger(__name__)

def worker(connection,kind,path,output,config,review_items):
    try:
        from .perception import normalize, traditional, generative, local_evidence
        # Keep model startup messages out of the CLI's JSON output.
        with redirect_stdout(sys.stderr):
            image=normalize(path)
            if kind=='A':
                instances,metadata=traditional(image,config,output)
            elif kind == 'B':
                if config.multiview.enabled:
                    from .multiview import inventory
                    instances,metadata=inventory(path,config,output)
                else:
                    instances,metadata=generative(path,config)
            elif kind == 'region':
                from .regions import REGION_PROMPT
                instances,metadata=generative(path,config,prompt=REGION_PROMPT)
            else:
                instances,metadata=[],local_evidence(image, review_items, config, output)
        connection.send({'instances':[i.model_dump() for i in instances],'metadata':metadata})
    except Exception as error:
        code = error.code if isinstance(error, InferenceError) else (
            'MODEL_UNAVAILABLE' if isinstance(error, (FileNotFoundError, ImportError))
            else 'INFERENCE_FAILED'
        )
        event(log, 'worker_failed', branch=kind, error_code=code, error_type=type(error).__name__)
        connection.send({'error': code})
    finally:
        connection.close()

class Runtime:
    def __init__(self,config):
        self.config=config
        self.failures={'A':0,'B':0,'review':0,'region':0}
        self.open_until={'A':0,'B':0,'review':0,'region':0}
        self.lock=threading.Lock()

    def run(self,kind,path,output,review_items=None):
        with self.lock:
            if time.monotonic()<self.open_until[kind]:
                raise InferenceError('CIRCUIT_OPEN')
            context=mp.get_context('spawn')
            reader,writer=context.Pipe(duplex=False)
            process=context.Process(target=worker,args=(writer,kind,path,output,self.config,review_items))
            start=time.perf_counter()
            try:
                process.start()
                writer.close()
                if not reader.poll(self.config.runtime.timeout_seconds):
                    raise InferenceError('INFERENCE_TIMEOUT')
                try:
                    result=reader.recv()
                except EOFError:
                    raise InferenceError('WORKER_EXITED')
                if 'error' in result:
                    raise InferenceError(result['error'])
                result['metadata']['latency_seconds']=time.perf_counter()-start
                self.failures[kind]=0
                return result
            except InferenceError as error:
                self.failures[kind]+=1
                if self.failures[kind]>=self.config.runtime.circuit_failures:
                    self.open_until[kind]=time.monotonic()+self.config.runtime.cooldown_seconds
                event(log, 'runtime_failure', run_id=Path(output).name, branch=kind, error_code=error.code, elapsed_seconds=time.perf_counter()-start)
                raise
            finally:
                if process.pid:
                    if process.is_alive():
                        process.terminate()
                    process.join()
                reader.close()
                writer.close()
