from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.fixture
def run_app(monkeypatch):
    def run(model_dir):
        monkeypatch.setenv("FLIGHT_MODEL_DIR", str(model_dir))
        app = AppTest.from_file(APP, default_timeout=60).run()
        assert not app.exception
        return app

    return run


def test_app_explains_missing_model(run_app, tmp_path):
    app = run_app(tmp_path)
    assert "No trained model" in app.warning[0].value
    assert not app.button


def test_app_predicts(run_app, trained):
    app = run_app(trained[0] / "models")
    app.button[0].click().run()
    assert not app.exception and not app.error
    price = next(m for m in app.metric if m.label == "Predicted price")
    assert float(price.value.replace(",", "")) > 0


def test_app_never_offers_same_city(run_app, trained):
    app = run_app(trained[0] / "models")
    for city in app.selectbox[0].options:
        app.selectbox[0].select(city).run()
        assert city not in app.selectbox[1].options
