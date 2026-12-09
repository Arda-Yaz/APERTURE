import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import uvicorn

root = Path(__file__).resolve().parents[1]
import preview_web as preview
import web_runtime


def worker(pipe):
    experience = preview.experience
    database = Path(os.environ['APERTURE_BROWSER_CONTINUATION_DB'])
    experience._STORE = experience.ExperienceStore(database)
    episode = None
    while (request := pipe.recv()) is not None:
        source = request.get('source')
        if episode is None:
            episode = experience.start_episode(metadata={'source': source} if source else {})
        mode = request.get('mode', 'chat')
        message = request['message']
        turn = experience.start_turn(message, mode=mode)
        pipe.send(('episode', {'episode_id': episode}))
        if message == 'chat-two':
            release = database.with_suffix('.release')
            deadline = monotonic() + 30
            while not release.exists() and monotonic() < deadline:
                sleep(0.05)
            if not release.exists():
                pipe.send(('failed', {'episode_id': episode, 'turn_id': turn,
                                      'message': 'Fixture release timed out.'}))
                continue
            release.unlink()
        response = 'Fixture ' + mode + ' ' + message
        if source:
            response += ' with ' + ', '.join(item['content'] for item in request['history'])
        experience.record_assistant_message(turn, response, mode=mode)
        pipe.send(('completed', {'answer': response, 'episode_id': episode, 'turn_id': turn}))


if __name__ == '__main__':
    scratch = root / '.reliability-tmp'
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='continuation-browser-', dir=scratch) as directory:
        path = Path(directory)
        memory, experience, goals = preview.seed(path)
        os.environ['APERTURE_BROWSER_CONTINUATION_DB'] = str(experience)
        web_runtime.MAX_SESSIONS = 1
        app = preview.create_app(memory_db=memory, experience_db=experience, goals_db=goals,
                                 evaluation_dir=path / 'reports', runtime=preview.WebRuntime(worker=worker),
                                 probe=lambda: {'status': 'unavailable', 'model': 'fixture'})
        server = uvicorn.Server(uvicorn.Config(
            app, host='127.0.0.1', port=int(os.environ.get('APERTURE_BROWSER_PORT', '8797')),
            access_log=False,
        ))

        @app.post('/api/_smoke/shutdown')
        def request_shutdown():
            server.should_exit = True
            return {'ok': True}

        @app.post('/api/_smoke/release-turn')
        def release_turn():
            experience.with_suffix('.release').touch()
            return {'ok': True}

        server.run()
