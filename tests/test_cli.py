import json
import re

from typer.testing import CliRunner

from llm_loadtest import __version__
from llm_loadtest.cli import app

runner = CliRunner(env={"COLUMNS": "200"})
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def test_version_and_help():
    assert __version__ in ANSI.sub("", runner.invoke(app, ["--version"]).output)
    # Typer/rich force colors on CI (GITHUB_ACTIONS), which splits option names with ANSI codes.
    out = ANSI.sub("", runner.invoke(app, ["run", "--help"]).output)
    assert "--concurrency" in out and "--slo-ttft-ms" in out


def test_cli_end_to_end_against_live_server(live_server, tmp_path):
    result = runner.invoke(
        app,
        [
            "run",
            "-u",
            live_server,
            "-m",
            "fake",
            "-c",
            "1,4",
            "-n",
            "8",
            "--max-tokens",
            "8",
            "--input-tokens",
            "64",
            "--gpu-cost-per-hour",
            "2",
            "-o",
            str(tmp_path),
            "--raw",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Best goodput" in result.output
    data = json.loads((tmp_path / "results.json").read_text())
    assert [lv["successful"] for lv in data["levels"]] == [8, 8]
    assert len(data["raw"][1]["requests"]) == 8
    assert data["levels"][0]["ttft_ms"]["p50"] >= 35  # fake server TTFT is 40 ms
    assert (tmp_path / "report.md").exists() and (tmp_path / "report.html").exists()

    rerender = runner.invoke(app, ["report", str(tmp_path / "results.json"), "--report", "md"])
    assert rerender.exit_code == 0, rerender.output


def test_cli_exit_code_when_everything_fails(tmp_path):
    result = runner.invoke(
        app,
        [
            "run",
            "-u",
            "http://127.0.0.1:9/v1",
            "-m",
            "x",
            "-c",
            "1",
            "-n",
            "2",
            "--timeout",
            "2",
            "-o",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 1
    assert "All requests failed" in result.output


def test_cli_rejects_bad_concurrency():
    result = runner.invoke(app, ["run", "-m", "x", "-c", "1,abc"])
    assert result.exit_code != 0
