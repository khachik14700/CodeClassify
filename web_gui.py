#!/usr/bin/env python3
"""Local browser interface for the CodeClassify classifier."""

from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import re
import secrets
import subprocess
from urllib.parse import parse_qs


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_EXECUTABLE = PROJECT_ROOT / "build" / "codeclassify"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "model.txt"
PORT = 8000
MAX_FORM_BYTES = 65536


def run_prediction(executable: Path, model: Path, question: str) -> str:
    if not question.strip():
        raise ValueError("Enter a question to classify.")

    try:
        result = subprocess.run(
            [str(executable), "predict", str(model), question],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except FileNotFoundError as error:
        raise RuntimeError(f"Classifier executable not found: {executable}") from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Prediction timed out.") from error

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr.strip() or f"Classifier exited with status {result.returncode}."
        )
    return result.stdout.strip()


def render_result(result: str, is_error: bool) -> str:
    if not result:
        return """
          <div class="empty-state">
            <div class="empty-icon" aria-hidden="true">&lt;/&gt;</div>
            <h3>Your result will appear here</h3>
            <p>Enter a question and select <strong>Predict language</strong> to get started.</p>
          </div>"""
    if is_error:
        return f'<div class="error" role="alert">{escape(result)}</div>'

    lines = result.splitlines()
    prediction = re.fullmatch(r"Prediction: (C#|Java|JavaScript|Python)", lines[0])
    scores = []
    for line in lines[1:]:
        if not line.strip():
            continue
        match = re.fullmatch(r"(C#|Java|JavaScript|Python) (\d+(?:\.\d+)?)%", line)
        if not match or float(match[2]) > 100:
            break
        scores.append((match[1], match[2]))
    else:
        if prediction and {name for name, _ in scores} == {
            "C#", "Java", "JavaScript", "Python"
        } and len(scores) == 4:
            bars = "".join(
                f'<div class="score"><div class="score-label"><span>{escape(name)}</span>'
                f'<strong>{escape(value)}%</strong></div><div class="track" '
                f'role="progressbar" aria-label="{escape(name)}" aria-valuemin="0" '
                f'aria-valuemax="100" aria-valuenow="{escape(value)}">'
                f'<div class="fill" style="width: {escape(value)}%"></div></div></div>'
                for name, value in scores
            )
            return f"""
          <div class="prediction"><span class="overline">MOST LIKELY LANGUAGE</span>
            <h3>{escape(prediction[1])}</h3>
            <p>Based on the words in your question</p>
          </div>
          <div class="score-heading">All language scores</div>{bars}
          <p class="result-note">Scores are model estimates, not guarantees.</p>"""
    return f'<pre class="raw-result">{escape(result)}</pre>'


class ClassifierServer(HTTPServer):
    def __init__(self, address: tuple[str, int]) -> None:
        super().__init__(address, ClassifierHandler)
        self.form_token = secrets.token_urlsafe(32)


class ClassifierHandler(BaseHTTPRequestHandler):
    @property
    def classifier_server(self) -> ClassifierServer:
        if not isinstance(self.server, ClassifierServer):
            raise TypeError("ClassifierHandler requires a ClassifierServer")
        return self.server

    def is_local_host(self) -> bool:
        port = self.classifier_server.server_port
        return self.headers.get("Host") in (f"localhost:{port}", f"127.0.0.1:{port}")

    def show_page(
        self, question: str = "", model: str = "", result: str = "", is_error: bool = False
    ) -> None:
        result_content = render_result(result, is_error)
        settings_open = " open" if is_error or model != str(DEFAULT_MODEL) else ""
        page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CodeClassify</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; color: #19243c; background: #f5f7fc; font: 16px/1.5 system-ui, sans-serif; }}
    header {{ background: white; border-bottom: 1px solid #e6eaf2; }}
    .header-inner {{ max-width: 1120px; margin: auto; padding: 18px 24px; display: flex;
                     align-items: center; justify-content: space-between; gap: 16px; }}
    .brand {{ display: flex; align-items: center; gap: 10px; font-size: 19px; font-weight: 750;
              letter-spacing: -.04em; }}
    .brand-icon {{ display: grid; place-items: center; width: 36px; height: 36px;
                   border-radius: 11px; color: white; background: #4f46e5; font-size: 13px; }}
    .local {{ font-size: 12px; font-weight: 650; color: #287452; background: #e7f7ee;
              border-radius: 99px; padding: 6px 11px; white-space: nowrap; }}
    main {{ max-width: 1120px; margin: auto; padding: 54px 24px 70px; }}
    .eyebrow {{ color: #5146de; font-size: 12px; font-weight: 800; letter-spacing: .12em; }}
    h1 {{ font-size: clamp(30px, 5vw, 44px); letter-spacing: -.045em; line-height: 1.1;
          margin: 12px 0; }}
    .intro {{ color: #64708a; max-width: 620px; margin: 0; }}
    .layout {{ display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr);
               gap: 22px; align-items: stretch; margin-top: 34px; }}
    .card {{ background: white; border: 1px solid #e6eaf2; border-radius: 18px;
             padding: 28px; box-shadow: 0 12px 35px rgba(34, 49, 92, .05); }}
    .card-heading {{ display: flex; align-items: flex-start; justify-content: space-between;
                     gap: 12px; margin-bottom: 24px; }}
    h2 {{ margin: 0; font-size: 19px; letter-spacing: -.025em; }}
    .subtitle {{ color: #758098; font-size: 14px; margin: 4px 0 0; }}
    .step {{ color: #6058dc; background: #f0efff; border-radius: 8px; padding: 5px 9px;
             font-size: 12px; font-weight: 750; }}
    label {{ display: block; font-size: 14px; font-weight: 700; margin-bottom: 8px; }}
    textarea, input {{ display: block; width: 100%; border: 1px solid #d6ddeb; border-radius: 10px;
                       padding: 13px; color: #19243c; background: #fbfcff; font: inherit; }}
    textarea {{ min-height: 190px; resize: vertical; }}
    textarea::placeholder {{ color: #97a1b5; }}
    textarea:focus, input:focus, button:focus-visible, summary:focus-visible {{
      outline: 3px solid #c8c5ff; outline-offset: 2px; border-color: #6058e8; }}
    .hint {{ color: #758098; font-size: 13px; margin: 9px 0 0; }}
    details {{ margin-top: 20px; color: #586681; font-size: 14px; }}
    summary {{ cursor: pointer; font-weight: 650; }}
    details label {{ margin-top: 15px; color: #19243c; }}
    details input {{ font-size: 13px; }}
    .actions {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 22px; }}
    button {{ border: 0; border-radius: 10px; padding: 12px 18px; font: inherit;
              font-weight: 700; cursor: pointer; }}
    .primary {{ background: #4f46e5; color: white; flex: 1; }}
    .primary:hover {{ background: #4038c6; }}
    .secondary {{ color: #4b5470; background: #f0f2f8; }}
    .secondary:hover {{ background: #e6e9f2; }}
    .privacy {{ color: #8190a8; font-size: 12px; margin: 18px 0 0; }}
    .empty-state {{ min-height: 300px; display: flex; flex-direction: column; align-items: center;
                    justify-content: center; text-align: center; color: #758098; }}
    .empty-icon {{ display: grid; place-items: center; width: 62px; height: 62px;
                   border-radius: 20px; background: #f0efff; color: #6058dc;
                   font-size: 19px; font-weight: 800; }}
    .empty-state h3 {{ color: #34415d; font-size: 16px; margin: 18px 0 4px; }}
    .empty-state p {{ max-width: 260px; font-size: 14px; margin: 0; }}
    .prediction {{ background: #f3f2ff; border: 1px solid #e5e3ff; border-radius: 12px; padding: 20px; }}
    .overline {{ color: #6a61d5; font-size: 11px; letter-spacing: .1em; font-weight: 800; }}
    .prediction h3 {{ color: #31288f; font-size: 28px; margin: 4px 0 0; }}
    .prediction p, .result-note {{ color: #758098; font-size: 13px; margin: 2px 0 0; }}
    .score-heading {{ font-weight: 700; font-size: 14px; margin: 24px 0 14px; }}
    .score {{ margin-bottom: 14px; }}
    .score-label {{ display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 6px; }}
    .track {{ height: 8px; background: #eef0f6; border-radius: 99px; overflow: hidden; }}
    .fill {{ height: 100%; background: #6b63eb; border-radius: inherit; }}
    .result-note {{ margin-top: 20px; }}
    .error {{ color: #a52e38; background: #fff1f1; border: 1px solid #ffd4d6; border-radius: 10px;
              padding: 16px; white-space: pre-wrap; overflow-wrap: anywhere; }}
    .raw-result {{ background: #f6f7fb; border-radius: 10px; padding: 16px;
                   white-space: pre-wrap; overflow-wrap: anywhere; }}
    @media (max-width: 760px) {{ main {{ padding-top: 36px; }} .layout {{ grid-template-columns: 1fr; }}
      .card {{ padding: 22px; }} .empty-state {{ min-height: 200px; }} }}
  </style>
</head>
<body>
  <header><div class="header-inner">
    <div class="brand"><span class="brand-icon" aria-hidden="true">&lt;/&gt;</span> CodeClassify</div>
    <span class="local">Runs locally</span>
  </div></header>
  <main>
    <span class="eyebrow">LANGUAGE CLASSIFIER</span>
    <h1>What's the question about?</h1>
    <p class="intro">Paste a programming question and discover which language it is most likely about.</p>
    <div class="layout">
      <section class="card">
        <div class="card-heading"><div><h2>Your question</h2>
          <p class="subtitle">Include details and code for a better prediction.</p></div>
          <span class="step">01</span></div>
        <form method="post" action="/">
          <input type="hidden" name="token" value="{escape(self.classifier_server.form_token)}">
          <label for="question">Question text</label>
          <textarea id="question" name="question" rows="7" required
            placeholder="e.g. How do I convert a pandas dataframe to a numpy array?">{escape(question)}</textarea>
          <p class="hint">Works with C#, Java, JavaScript and Python questions.</p>
          <details id="model-settings"{settings_open}>
            <summary>Model settings</summary>
            <label for="model">Model file path</label>
            <input id="model" name="model" value="{escape(model, quote=True)}" required>
            <p class="hint">Use a path on Linux / WSL. The default works if you trained the model as described in the README.</p>
          </details>
          <div class="actions">
            <button class="primary" type="submit">Predict language &rarr;</button>
            <button class="secondary" type="button" id="clear">Clear</button>
          </div>
        </form>
        <p class="privacy">Your question stays on this computer.</p>
      </section>
      <section class="card" aria-labelledby="results-heading">
        <div class="card-heading"><div><h2 id="results-heading">Prediction</h2>
          <p class="subtitle">See how the languages compare.</p></div>
          <span class="step">02</span></div>
        <div id="result-content" aria-live="polite">{result_content}</div>
      </section>
    </div>
  </main>
  <template id="empty-result">{render_result("", False)}</template>
  <script>
    document.getElementById("clear").addEventListener("click", () => {{
      const question = document.getElementById("question");
      question.value = "";
      const empty = document.getElementById("empty-result");
      document.getElementById("result-content").replaceChildren(empty.content.cloneNode(true));
      question.focus();
    }});
    document.getElementById("model").addEventListener("invalid", () => {{
      document.getElementById("model-settings").open = true;
    }});
  </script>
</body>
</html>"""
        body = page.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self.is_local_host():
            self.send_error(403, "Use localhost to access this application")
        elif self.path != "/":
            self.send_error(404)
        else:
            self.show_page(model=str(DEFAULT_MODEL))

    def do_POST(self) -> None:
        if not self.is_local_host():
            self.send_error(403, "Use localhost to access this application")
            return
        if self.path != "/":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/x-www-form-urlencoded":
            self.send_error(415)
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.send_error(400, "Invalid content length")
            return
        if not 0 <= length <= MAX_FORM_BYTES:
            self.send_error(413, "Form is too large")
            return
        try:
            form = parse_qs(self.rfile.read(length).decode("utf-8"), keep_blank_values=True)
        except UnicodeDecodeError:
            self.send_error(400, "Invalid form encoding")
            return
        if form.get("token") != [self.classifier_server.form_token]:
            self.send_error(403, "Invalid form token")
            return
        question = form.get("question", [""])[0]
        model = form.get("model", [""])[0].strip()
        is_error = False
        try:
            if not model:
                raise ValueError("Enter a model file path.")
            result = run_prediction(DEFAULT_EXECUTABLE, Path(model), question)
        except (OSError, RuntimeError, ValueError) as error:
            result = f"Error: {error}"
            is_error = True
        self.show_page(question, model, result, is_error)


def main() -> None:
    with ClassifierServer(("127.0.0.1", PORT)) as server:
        print(f"Open http://localhost:{PORT} in your browser. Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    main()
