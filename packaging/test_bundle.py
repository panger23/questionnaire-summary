"""对解压成品做端到端测试。合成问卷和模拟视觉接口都只在测试机上使用。"""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen

import openpyxl
import pymupdf


def sample_pdf():
    with pymupdf.open() as doc:
        h = [150, 200, 225, 250, 290, 330, 370, 410, 450, 490, 530]
        v = [30, 70] + list(range(276, 695, 38)) + [812]
        header = [30, 112, 338, 416, 486, 576, 734, 812]
        for flagged in (False, True):
            page = doc.new_page(width=842, height=595)
            for i, y in enumerate(h):
                left, right = (v[2], v[12]) if i in (2, 3) else (v[0], v[-1])
                page.draw_line((left, y), (right, y))
            for x in header:
                page.draw_line((x, h[0]), (x, h[1]))
            for x in v:
                page.draw_line((x, h[1]), (x, h[-1]))
            fields = ["项目名称", "测试分行专项审计", "审计组长", "张三", "组长助手", "李四", "备注"]
            for x, field in zip(header, fields):
                page.insert_text((x + 6, 181), field, fontname="china-s", fontsize=15)
            for i in range(5):
                page.insert_text((v[2+i] + 7, h[4+i] + 26), str(10-i), fontsize=18)
            if flagged:
                page.insert_text((v[3] + 7, h[4] + 26), "9", fontsize=15)
        doc.new_page(width=842, height=595)
        return doc.tobytes()


class VisionStub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = body["messages"][0]["content"]
        assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
        value = json.dumps({"score": 8, "marks": 1})
        response = {"choices": [{"index": 0, "message": {"role": "assistant", "content": value}}]}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(response).encode())


def check(port, vision_port):
    def api(path, data=None, kind="application/json"):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        req = Request(f"http://127.0.0.1:{port}" + path, data, {"Content-Type": kind})
        with urlopen(req, timeout=30) as res:
            return json.load(res) if res.headers.get_content_type() == "application/json" else res.read()

    for _ in range(90):
        try:
            assert b"/api/upload" in api("/")
            break
        except OSError:
            time.sleep(1)
    else:
        raise RuntimeError("app did not start")
    pdf = sample_pdf()
    for mode in ("code", "flagged", "all"):
        if mode == "flagged":
            api("/api/config", {"api_base": f"http://127.0.0.1:{vision_port}/v1",
                                "model": "test", "api_key": "offline-test"})
        body = (f'--form\r\nContent-Disposition: form-data; name="mode"\r\n\r\n{mode}\r\n'
                '--form\r\nContent-Disposition: form-data; name="file"; filename="sample.pdf"\r\n'
                'Content-Type: application/pdf\r\n\r\n').encode() + pdf + b'\r\n--form--\r\n'
        job = api("/api/upload", body, "multipart/form-data; boundary=form")
        base = "/api/jobs/" + job["job_id"]
        for _ in range(180):
            status = api(base)
            if status["status"] in ("done", "error"):
                break
            time.sleep(1)
        assert status["status"] == "done", status
        result = api(base + "/result")
        a, b = result["rows"]
        assert result["stats"]["blank_pages"] == [3]
        assert all((r["branch"], r["lead"], r["assistant"]) == ("测试分行专项审计", "张三", "李四")
                   for r in (a, b)), result
        if mode == "code":
            assert a["scores"] == [10, 9, 8, 7, 6] and b["flags"] and not a["flags"], result
            assert api(base + "/page/1").startswith(b"\x89PNG")
            assert api(base + "/edit", {"page": 1, "row": 0, "score": 7})["row"]["total"] == 37
            book = openpyxl.load_workbook(io.BytesIO(api(base + "/download")), data_only=True)
            assert book.sheetnames == ["明细", "汇总", "说明"] and book["明细"]["K2"].value == 37
        else:
            assert b["llm_scores"] == [8] * 5 and b["agree"] is False, result
            assert a["llm_scores"] == (None if mode == "flagged" else [8] * 5), result
            assert api(base + "/adopt", {"page": 2})["row"]["total"] == 40
        print("PASS", mode)
    assert not api("/api/config/clear", {})["has_key"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), VisionStub) as stub:
        threading.Thread(target=stub.serve_forever, daemon=True).start()
        env = dict(os.environ, QSUM_CONFIG=str(Path(tmp) / "test.json"), NO_PROXY="*", no_proxy="*")
        env.pop("DASHSCOPE_API_KEY", None)
        port = 8799
        app = subprocess.Popen([*sys.argv[1:], "--no-browser", "--port", str(port)], env=env)
        try:
            check(port, stub.server_port)
        finally:
            app.terminate()
            app.wait(timeout=10)
