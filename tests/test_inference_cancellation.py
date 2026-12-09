"""Exercise request cancellation without a running Ollama service."""

import asyncio
from time import monotonic, sleep
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import inference
from run_cancellation import cancel_check, cancellable_inference
from web_runtime import WebRuntime


def blocked_inference_worker(pipe):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exception):
            return None

        async def chat(self, **request):
            if request['messages'][0]['content'] == 'blocked':
                pipe.send(('inference_started', {}))
                await asyncio.sleep(30)
            return SimpleNamespace(message=SimpleNamespace(content='The next request succeeded.'))

    token = cancellable_inference.set(True)
    try:
        with patch.object(inference.ollama, 'AsyncClient', return_value=FakeClient()):
            while (request := pipe.recv()) is not None:
                try:
                    result = inference.chat(messages=[{'role': 'user', 'content': request['message']}])
                    pipe.send(('completed', {'answer': result.message.content}))
                except inference.InferenceError as exc:
                    pipe.send(('stopped', {}) if exc.code == 'cancelled' else ('failed', {'message': str(exc)}))
    finally:
        cancellable_inference.reset(token)


class InferenceCancellationTests(unittest.TestCase):
    def test_web_stop_releases_worker_slot_without_waiting_for_inference_timeout(self):
        runtime = WebRuntime(worker=blocked_inference_worker)
        self.addCleanup(runtime.shutdown)

        def await_event(run, kind, timeout):
            deadline = monotonic() + timeout
            while monotonic() < deadline:
                for event in runtime.events(**run):
                    if event['type'] == kind:
                        return event['data']
                sleep(0.01)
            self.fail(f'Worker did not emit {kind}')

        run = runtime.start(message='blocked')
        await_event(run, 'inference_started', 8)
        runtime.stop(**run)
        await_event(run, 'stopped', 2)
        new_run = runtime.start(session_id=run['session_id'], message='next')
        self.assertEqual(await_event(new_run, 'completed', 2)['answer'], 'The next request succeeded.')

    def test_stop_cancels_pending_transport_and_next_request_can_finish(self):
        stopped = False
        closed = []
        cancelled = []

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exception):
                closed.append(True)

            async def chat(self, **request):
                nonlocal stopped
                self_options = request['options']
                if request['messages']:
                    def stop():
                        nonlocal stopped
                        stopped = True

                    asyncio.get_running_loop().call_soon(stop)
                    try:
                        await asyncio.sleep(5)
                    except asyncio.CancelledError:
                        cancelled.append(True)
                        raise
                return SimpleNamespace(message=SimpleNamespace(content=str(self_options['num_predict'])))

        cancel_token = cancel_check.set(lambda: stopped)
        transport_token = cancellable_inference.set(True)
        self.addCleanup(cancel_check.reset, cancel_token)
        self.addCleanup(cancellable_inference.reset, transport_token)
        with patch.object(inference.ollama, 'AsyncClient', return_value=FakeClient()):
            with self.assertRaises(inference.InferenceError) as stopped_request:
                inference.chat(messages=[{'role': 'user', 'content': 'Stop this fixture.'}])
            self.assertEqual(stopped_request.exception.code, 'cancelled')
            self.assertEqual(cancelled, [True])
            self.assertEqual(closed, [True])
            stopped = False
            result = inference.chat(messages=[], options={'num_predict': 42})
        self.assertEqual(result.message.content, '42')
        self.assertEqual(closed, [True, True])
