"""GitHub Codespaces provisioning contract (devcontainer + start.sh)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_devcontainer_provisions_python_312_and_forwards_streamlit() -> None:
    config = json.loads(
        (ROOT / ".devcontainer" / "devcontainer.json").read_text(
            encoding="utf-8"
        )
    )
    assert "3.12" in config["image"]
    assert config["forwardPorts"] == [8501]
    port = config["portsAttributes"]["8501"]
    assert "Streamlit" in port["label"]
    assert port["protocol"] == "http"
    assert config["postCreateCommand"] == "bash .devcontainer/setup.sh"
    assert config["postStartCommand"] == "bash .devcontainer/start-ollama.sh"
    assert config["remoteEnv"]["OLLAMA_MODEL"] == "qwen2.5:7b-instruct"


def test_setup_script_delegates_to_start_install_only() -> None:
    setup = (ROOT / ".devcontainer" / "setup.sh").read_text(encoding="utf-8")
    assert "bash ./start.sh --install-only" in setup
    assert "requirements-dev.txt" in setup
    assert ".venv/bin/python" in setup


def test_start_script_installs_everything_standalone() -> None:
    start = (ROOT / "start.sh").read_text(encoding="utf-8")
    # Venv creation/reuse with Python 3.11/3.12 detection.
    assert "python3.12" in start and "python3.11" in start
    assert "-m venv .venv" in start
    assert "-r requirements.txt" in start
    # Tesseract + Ollama install/start/pull, respecting OLLAMA_MODEL.
    assert "tesseract-ocr-ara" in start
    assert "https://ollama.com/install.sh" in start
    assert "ollama serve" in start
    assert "ollama pull" in start
    assert 'MODEL="${OLLAMA_MODEL:-qwen2.5:7b-instruct}"' in start
    # Slow pull: bounded wait + background continuation, UI still opens.
    assert "timeout 1200 ollama pull" in start
    assert "nohup ollama pull" in start
    # .env loaded without printing values; key presence yes/no only.
    assert "GROQ_API_KEY=$groq_present" in start
    assert "GEMINI_API_KEY=$gemini_present" in start
    assert "set -euo pipefail" in start
    assert "--install-only" in start


def test_start_script_binds_proxy_friendly_streamlit() -> None:
    start = (ROOT / "start.sh").read_text(encoding="utf-8")
    assert "ollama serve" in start
    assert "--server.address 0.0.0.0" in start
    assert "--server.port 8501" in start
    assert "--server.headless true" in start
    assert "--server.enableCORS false" in start
    assert "--server.enableXsrfProtection false" in start
    assert 'exec "$VENV_PYTHON" -m streamlit run app.py' in start


def test_streamlit_config_binds_codespaces_port() -> None:
    config = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'address = "0.0.0.0"' in config
    assert "port = 8501" in config
    assert "headless = true" in config


def test_shell_scripts_parse() -> None:
    for script in (
        ".devcontainer/setup.sh",
        ".devcontainer/start-ollama.sh",
        "start.sh",
    ):
        completed = subprocess.run(
            ["bash", "-n", script],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, (script, completed.stderr)
