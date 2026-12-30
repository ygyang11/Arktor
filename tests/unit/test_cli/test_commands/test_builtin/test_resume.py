from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from agent_cli.commands.builtin.resume import CMD
from agent_harness.session.base import SessionState
from agent_harness.session.file_session import FileSession

from ..conftest import render_output


async def test_resume_lists_only_matching_and_legacy_sessions(tmp_path: Path) -> None:
    for sid, cwd in (
        ("active", str(Path.cwd())),
        ("local", str(Path.cwd())),
        ("legacy", None),
        ("foreign", str(tmp_path)),
    ):
        await FileSession(sid, path=tmp_path).save_state(SessionState(session_id=sid, cwd=cwd))
    ctx = MagicMock(session_id="active", session_backend=FileSession("active", path=tmp_path))

    result = await CMD.handler(ctx, "")
    output = render_output(result.output)
    assert "local" in output
    assert "legacy" in output
    assert "foreign" not in output
    assert "active" not in output


async def test_resume_by_id_checks_directory(tmp_path: Path) -> None:
    for sid, cwd in (
        ("local", str(Path.cwd())),
        ("legacy", None),
        ("foreign", str(tmp_path)),
    ):
        await FileSession(sid, path=tmp_path).save_state(SessionState(session_id=sid, cwd=cwd))
    ctx = MagicMock(session_id="active", session_backend=FileSession("active", path=tmp_path))

    assert (await CMD.handler(ctx, "local")).new_session_id == "local"
    assert (await CMD.handler(ctx, "legacy")).new_session_id == "legacy"
    result = await CMD.handler(ctx, "foreign")
    assert result.new_session_id is None
    assert "another directory" in render_output(result.output)
