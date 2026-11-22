"""Hard deadlines terminate worker processes. Breakers are per engine."""
from contextlib import redirect_stdout
import logging
import multiprocessing as mp
import sys
import threading
import time

log=logging.getLogger(__name__)

class InferenceError(RuntimeError):
    def __init__(self,code):
        self.code=code
        super().__init__(code)


def worker(connection,kind,path,output,config):
    try:
        from .perception import normalize, traditional, generative
        # Keep model startup messages out of the CLI's JSON output.
        with redirect_stdout(sys.stderr):
            image=normalize(path)
            if kind=='A':
                instances,metadata=traditional(image,config,output)
            else:
                instances,metadata=generative(path,config)
        connection.send({'instances':[i.model_dump() for i in instances],'metadata':metadata})
    except Exception as error:
        log.exception('inference_failed',extra={'engine':kind})
        connection.send({'error':type(error).__name__})
    finally:
        connection.close()

class Runtime:
    def __init__(self,config):
        self.config=config
        self.failures={'A':0,'B':0}
        self.open_until={'A':0,'B':0}
        self.lock=threading.Lock()

    def run(self,kind,path,output):
        with self.lock:
            if time.monotonic()<self.open_until[kind]:
                raise InferenceError('CIRCUIT_OPEN')
            context=mp.get_context('spawn')
            reader,writer=context.Pipe(duplex=False)
            process=context.Process(target=worker,args=(writer,kind,path,output,self.config))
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
                    raise InferenceError('INFERENCE_FAILED')
                result['metadata']['latency_seconds']=time.perf_counter()-start
                self.failures[kind]=0
                return result
            except InferenceError:
                self.failures[kind]+=1
                if self.failures[kind]>=self.config.runtime.circuit_failures:
                    self.open_until[kind]=time.monotonic()+self.config.runtime.cooldown_seconds
                log.exception('runtime_failure',extra={'engine':kind})
                raise
            finally:
                if process.pid:
                    if process.is_alive():
                        process.terminate()
                    process.join()
                reader.close()
                writer.close()
