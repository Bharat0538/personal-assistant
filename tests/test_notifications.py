"""Desktop notifications must pass user text as argv, never interpolate it into AppleScript."""

from __future__ import annotations

import tools.reminders as reminders


def test_osascript_gets_title_and_message_as_separate_argv_items(monkeypatch):
    calls = []
    monkeypatch.setattr(reminders.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(reminders.shutil, "which", lambda name: "/usr/bin/osascript" if name == "osascript" else None)
    monkeypatch.setattr(reminders.subprocess, "run", lambda argv, **kw: calls.append((argv, kw)))

    title = 'Bad "title" \\ end'
    message = 'say \\" then "quit"\nline two\r\n" & (do shell script "rm -rf ~") & "'
    assert reminders.send_desktop_notification(title, message) is True

    assert len(calls) == 1
    argv, kw = calls[0]
    assert kw.get("shell", False) is False
    assert argv[0] == "osascript" and argv[1] == "-e"
    script = argv[2]
    # The script is fixed: no user text is interpolated into it.
    assert message not in script and title not in script
    assert "do shell script" not in script
    # Message and title are each exactly one argv item, in the order the script reads them.
    assert argv[3:] == [message, title]
