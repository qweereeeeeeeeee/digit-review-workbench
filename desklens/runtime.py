"""Hard deadlines terminate worker processes. Breakers are per engine."""
from contextlib import contextmanager, redirect_stdout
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
            if kind in ('A_pixels','A_bottle'):
                from .pixel_inventory import allocate
                raw,metadata=traditional(image,config,output)
                if kind=='A_bottle':
                    raw=[i for i in raw if i.label=='bottle']
                    config=config.model_copy(deep=True)
                    config.vocabulary={'bottle':config.vocabulary.get('bottle',['bottle']),
                                       'distractor':config.bottle_distractors}
                    config.runtime.vocabulary_confidence=config.bottle_proposal_confidence
                if config.vocabulary:
                    from .vocabulary_detector import supplement
                    raw,metadata['vocabulary']=supplement(image,raw,config,output)
                from .brush_geometry import recover
                if kind=='A_pixels':
                    raw,metadata['brush_geometry']=recover(image,raw,config,output)
                metadata['raw_instances']=[i.model_dump() for i in raw]
                kept,metadata['ownership']=allocate(metadata['raw_instances'],image.size,config,output)
                ids={i['id'] for i in kept}
                instances=[i for i in raw if i.id in ids]
            elif kind in ('B_recount','B_bottle'):
                if kind=='B_bottle':
                    from .bottle_receipt import FOCUS
                    config=config.model_copy(deep=True)
                    config.inventory_focus=FOCUS
                from .recount import adaptive_inventory
                instances,metadata=adaptive_inventory(path,config,output)
            elif kind=='B_find':
                from .lost_found import query_prompt
                instances,metadata=generative(path,config,prompt=query_prompt(review_items))
            elif kind=='A':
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
            elif kind == 'region_foreground':
                from .region_verification import FOREGROUND_PROMPT
                instances,metadata=generative(path,config,prompt=FOREGROUND_PROMPT)
            elif kind == 'region_mask':
                from .region_mask import foreground_view
                instances,metadata=[],foreground_view(image,review_items,config,output)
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
        self.failures={k:0 for k in ('A','B','A_pixels','B_recount','A_bottle','B_bottle','B_find','review','region','region_mask','region_foreground')}
        self.open_until={k:0 for k in self.failures}
        self.lock=threading.Lock()

    @contextmanager
    def _budget(self, timeout_seconds):
        """Include queue wait in the caller's inference deadline."""
        timeout = self.config.runtime.timeout_seconds if timeout_seconds is None else timeout_seconds
        deadline = time.perf_counter() + timeout
        if timeout <= 0 or not self.lock.acquire(timeout=timeout):
            event(log, 'runtime_queue_timeout', error_code='INFERENCE_TIMEOUT')
            raise InferenceError('INFERENCE_TIMEOUT')
        try:
            yield deadline
        finally:
            self.lock.release()

    def run(self,kind,path,output,review_items=None,timeout_seconds=None):
        with self._budget(timeout_seconds) as deadline:
            if time.monotonic()<self.open_until[kind]:
                raise InferenceError('CIRCUIT_OPEN')
            context=mp.get_context('spawn')
            reader,writer=context.Pipe(duplex=False)
            process=context.Process(target=worker,args=(writer,kind,path,output,self.config,review_items))
            start=time.perf_counter()
            try:
                if time.perf_counter() >= deadline:
                    raise InferenceError('INFERENCE_TIMEOUT')
                process.start()
                writer.close()
                timeout = deadline - time.perf_counter()
                if timeout <= 0 or not reader.poll(timeout):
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
