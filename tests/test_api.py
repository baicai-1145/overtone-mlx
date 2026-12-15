from __future__ import annotations

import importlib.util
import io
import threading
import time
import unittest
import wave
from unittest.mock import patch

if all(importlib.util.find_spec(m) for m in ("fastapi", "httpx", "python_multipart", "uvicorn")):
    from fastapi.testclient import TestClient

    from overtone.api import create_app, run_server
else:
    raise unittest.SkipTest("Install the server extra and httpx to test the HTTP API")


def audio():
    data = io.BytesIO()
    with wave.open(data, "wb") as out:
        out.setparams((2, 3, 48000, 0, "NONE", ""))
        out.writeframes(b"\x00\x10\x02" * 96000)
    return data.getvalue()


class ApiTests(unittest.TestCase):
    def setUp(self):
        factory = patch("overtone.api.Overtone.from_pretrained")
        self.load = factory.start()
        self.addCleanup(factory.stop)
        self.restore = self.load.return_value._enhance_blocks
        self.restore.side_effect = lambda blocks, *args, **kwargs: blocks
        self.app = create_app(repo="weights", api_key="local-test", max_upload_mb=1)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.auth = {"Authorization": "Bearer local-test"}

    def test_one_resident_model_and_authenticated_routes(self):
        client = self.client
        self.assertEqual(client.get("/health").json()["status"], "ok")
        self.assertEqual(client.get("/docs").status_code, 200)
        self.assertEqual(client.get("/v1/models").status_code, 401)
        self.assertEqual(client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code, 401)
        models = client.get("/v1/models", headers=self.auth).json()
        self.assertEqual(models["loaded"], "small")
        self.assertCountEqual(models["models"], ["base", "small"])
        self.load.assert_called_once()
        self.assertEqual(self.load.call_args.kwargs["repo_id"], "weights")

    def test_docs_and_key_requirement(self):
        routes = self.client.get("/openapi.json").json()["paths"]
        for path in ("/v1/enhance", "/v1/enhance/stream", "/v1/jobs"):
            op = routes[path]["post"]
            self.assertIn("multipart/form-data", op["requestBody"]["content"])
            self.assertTrue(op["security"])
        self.assertIn("audio/wav", routes["/v1/enhance"]["post"]["responses"]["200"]["content"])
        with patch("overtone.api.uvicorn.run") as start:
            with self.assertRaises(SystemExit):
                run_server(host="0.0.0.0", port=8000, api_key=None)
            start.assert_not_called()
        with TestClient(create_app()) as public:
            self.assertEqual(public.get("/v1/models").status_code, 200)

    def test_validate_auth_and_upload_before_inference(self):
        post = self.client.post
        url = "/v1/enhance"
        self.assertEqual(post(url, content=b"not an upload").status_code, 401)
        self.assertEqual(post(url, headers=self.auth).status_code, 415)
        for field in ({"other": b"data"}, {"file": b""}):
            self.assertEqual(post(url, headers=self.auth, files=field).status_code, 422)
        huge = {"file": b"a" * (1024 * 1024 + 1)}
        self.assertEqual(post(url, headers=self.auth, files=huge).status_code, 413)
        headers = dict(self.auth, **{"Content-Type": "multipart/form-data; boundary=b"})
        chunks = iter([b'--b\r\nContent-Disposition: form-data; name="file"; filename="x"\r\n\r\n',
                       b"a" * (2 * 1024 * 1024), b"\r\n--b--\r\n"])
        self.assertEqual(post(url, headers=headers, content=chunks).status_code, 413)
        self.load.return_value._enhance_blocks.assert_not_called()

    def test_bad_audio_then_enhance_and_cleanup(self):
        response = self.client.post("/v1/enhance", files={"file": b"junk"}, headers=self.auth)
        self.assertEqual(response.status_code, 422)
        source = audio()
        response = self.client.post(
            "/v1/enhance", files={"file": ("../../unsafe", source)}, headers=self.auth
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "audio/wav")
        self.assertEqual(response.content, source)
        self.assertFalse(any(self.app.state.directory.iterdir()))

    def test_stream_same_pcm_and_reject_bad_audio_before_sending_header(self):
        url = "/v1/enhance/stream"
        response = self.client.post(url, files={"file": b"junk"}, headers=self.auth)
        self.assertEqual(response.status_code, 422)
        source = audio()
        response = self.client.post(url, files={"file": source}, headers=self.auth)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "audio/wav")
        self.assertNotIn("content-length", response.headers)
        self.assertEqual(response.content[:8], b"RIFF\xff\xff\xff\xff")
        self.assertEqual(response.content[44:], source[44:])
        self.assertFalse(any(self.app.state.directory.iterdir()))

    def wait_for_job(self, job_id):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            data = self.client.get(f"/v1/jobs/{job_id}", headers=self.auth).json()
            if data["status"] in ("failed", "completed"):
                return data
            time.sleep(0.01)
        self.fail(f"Job {job_id} did not finish")

    def test_async_result_and_failure(self):
        self.client.headers.update(self.auth)
        self.assertEqual(self.client.get("/v1/jobs/missing").status_code, 404)
        response = self.client.post("/v1/jobs", files={"file": audio()})
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.headers["location"], f"/v1/jobs/{response.json()['id']}")
        done = self.wait_for_job(response.json()["id"])
        self.assertEqual(done["status"], "completed")
        self.assertEqual(done["progress"], 1.0)
        self.assertEqual(done["processed_seconds"], 1.0)
        self.assertEqual(self.client.get(done["result_url"]).content, audio())
        response = self.client.post("/v1/jobs", files={"file": b"junk"})
        bad = self.wait_for_job(response.json()["id"])
        self.assertEqual(bad["status"], "failed")
        self.assertTrue(bad["error"])
        self.assertIsNone(bad["result_url"])
        self.assertEqual(self.client.get(f"/v1/jobs/{bad['id']}/result").status_code, 422)

    def test_one_queue_for_all_routes_with_progress(self):
        entered = threading.Event()
        release = threading.Event()

        def blocked(blocks, *args, **kwargs):
            yield next(blocks)
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            yield from blocks

        self.restore.side_effect = blocked
        self.client.headers.update(self.auth)
        files = {"file": audio()}
        with patch("overtone.api._MAX_PENDING", 2):
            try:
                first = self.client.post("/v1/jobs", files=files).json()["id"]
                self.assertTrue(entered.wait(2))
                info = self.client.get(f"/v1/jobs/{first}").json()
                self.assertEqual(info["status"], "running")
                self.assertTrue(0 < info["progress"] < 1)
                self.assertEqual(self.client.get(f"/v1/jobs/{first}/result").status_code, 409)
                second = self.client.post("/v1/jobs", files=files).json()
                self.assertEqual(second["status"], "queued")
                for url in ("/v1/jobs", "/v1/enhance", "/v1/enhance/stream"):
                    self.assertEqual(self.client.post(url, files=files).status_code, 429)
                self.assertEqual(self.client.get("/health").status_code, 200)
            finally:
                release.set()
        self.assertEqual(self.wait_for_job(second["id"])["status"], "completed")

    @patch("overtone.api._MAX_RESULTS", 1)
    def test_old_results_are_evicted_and_failures_are_private(self):
        self.client.headers.update(self.auth)
        first = self.client.post("/v1/jobs", files={"file": audio()}).json()
        done = self.wait_for_job(first["id"])
        self.restore.side_effect = RuntimeError("private detail")
        with self.assertLogs("overtone.api", level="ERROR"):
            second = self.client.post("/v1/jobs", files={"file": audio()}).json()
            failed = self.wait_for_job(second["id"])
        self.assertEqual(failed["status"], "failed")
        self.assertNotIn("private detail", failed["error"])
        self.assertEqual(self.client.get(done["result_url"]).status_code, 404)
        self.assertFalse(any(self.app.state.directory.iterdir()))

    @patch("overtone.api._RESULT_TTL", 0.05)
    def test_expired_result_is_removed_without_another_upload(self):
        self.client.headers.update(self.auth)
        location = self.client.post("/v1/jobs", files={"file": audio()}).headers["location"]
        deadline = time.monotonic() + 2
        while self.client.get(location).status_code != 404:
            if time.monotonic() > deadline:
                self.fail("Finished job did not expire")
            time.sleep(0.01)
        self.assertFalse(any(self.app.state.directory.iterdir()))
