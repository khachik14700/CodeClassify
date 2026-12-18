from http.client import HTTPConnection
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.parse import urlencode

from web_gui import ClassifierServer


class WebGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ClassifierServer(("127.0.0.1", 0))
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def request(self, method, path="/", body=None, headers=None):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, response.read().decode("utf-8")
        finally:
            connection.close()

    def submit(self, question, model="/tmp/model.txt", token=None):
        body = urlencode({
            "token": self.server.form_token if token is None else token,
            "question": question,
            "model": model,
        })
        return self.request(
            "POST", body=body, headers={"Content-Type": "application/x-www-form-urlencoded"}
        )

    def test_homepage_and_prediction_escape_output(self):
        status, page = self.request("GET")
        self.assertEqual(status, 200)
        self.assertIn("CodeClassify", page)
        with patch("web_gui.run_prediction", return_value="Prediction: Python <test>") as predict:
            status, page = self.submit("print('<hello>')")
        self.assertEqual(status, 200)
        self.assertIn("Prediction: Python &lt;test&gt;", page)
        self.assertIn("print(&#x27;&lt;hello&gt;&#x27;)", page)
        self.assertEqual(predict.call_args.args[2], "print('<hello>')")

    def test_classifier_error_is_visible(self):
        with patch("web_gui.run_prediction", side_effect=RuntimeError("Invalid model header")):
            status, page = self.submit("question")
        self.assertEqual(status, 200)
        self.assertIn("Error: Invalid model header", page)
        self.assertIn('role="alert"', page)
        self.assertIn('<details id="model-settings" open>', page)

    def test_prediction_displays_all_scores(self):
        prediction = (
            "Prediction: Python\n\nC# 10%\nJava 20.25%\n"
            "JavaScript 29.75%\nPython 40%\n"
        )
        with patch("web_gui.run_prediction", return_value=prediction):
            status, page = self.submit("question")
        self.assertEqual(status, 200)
        self.assertIn("<h3>Python</h3>", page)
        self.assertIn('aria-label="Java" aria-valuemin="0" aria-valuemax="100" '
                      'aria-valuenow="20.25"', page)
        self.assertIn('style="width: 40%"', page)

    def test_unexpected_output_is_displayed_as_text(self):
        with patch("web_gui.run_prediction", return_value="Unexpected <output>"):
            status, page = self.submit("question")
        self.assertEqual(status, 200)
        self.assertIn("Unexpected &lt;output&gt;", page)

    def test_rejects_invalid_token_and_nonlocal_host(self):
        with patch("web_gui.run_prediction") as predict:
            status, _ = self.submit("question", token="wrong")
            self.assertEqual(status, 403)
            status, _ = self.request("GET", headers={"Host": "example.com"})
            self.assertEqual(status, 403)
        predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
