"""Tests for the SQLite memory layer."""

from __future__ import annotations

import os

from assistant.memory import Memory


def _make_memory(tmp_path):
    return Memory(tmp_path / "memory.db")


def test_add_and_get_history(tmp_path):
    mem = _make_memory(tmp_path)
    mem.add_message("s1", "user", "Hello")
    mem.add_message("s1", "assistant", "Hi there!")
    mem.add_message("s1", "user", "How are you?")

    history = mem.get_history("s1")
    assert [m["role"] for m in history] == ["user", "assistant", "user"]
    assert history[0]["content"] == "Hello"
    assert history[1]["content"] == "Hi there!"
    mem.close()


def test_history_limit_returns_most_recent(tmp_path):
    mem = _make_memory(tmp_path)
    for i in range(6):
        mem.add_message("s1", "user", f"msg {i}")
    history = mem.get_history("s1", limit=2)
    assert [m["content"] for m in history] == ["msg 4", "msg 5"]
    mem.close()


def test_clear_history(tmp_path):
    mem = _make_memory(tmp_path)
    mem.add_message("s1", "user", "Hello")
    mem.clear_history("s1")
    assert mem.get_history("s1") == []
    mem.close()


def test_facts_roundtrip(tmp_path):
    mem = _make_memory(tmp_path)
    mem.set_fact("name", "Bharat")
    mem.set_fact("language", "Python")
    assert mem.get_fact("name") == "Bharat"
    assert mem.get_all_facts() == {"name": "Bharat", "language": "Python"}

    # Update an existing fact
    mem.set_fact("name", "Bharat A.")
    assert mem.get_fact("name") == "Bharat A."

    assert mem.remove_fact("language") is True
    assert mem.remove_fact("language") is False
    assert mem.get_all_facts() == {"name": "Bharat A."}
    mem.close()


def test_sessions(tmp_path):
    mem = _make_memory(tmp_path)
    mem.upsert_session("chat-1", title="First chat")
    mem.upsert_session("chat-1", title="First chat")  # idempotent
    sessions = mem.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == "chat-1"
    assert sessions[0]["title"] == "First chat"
    mem.close()


def test_get_context_includes_facts(tmp_path):
    mem = _make_memory(tmp_path)
    mem.set_fact("name", "Bharat")
    mem.add_message("s1", "user", "Hi")
    context = mem.get_context("s1")
    assert context[0]["role"] == "system"
    assert "Bharat" in context[0]["content"]
    assert context[-1]["content"] == "Hi"
    mem.close()


def test_context_without_facts(tmp_path):
    mem = _make_memory(tmp_path)
    mem.add_message("s1", "user", "Hi")
    context = mem.get_context("s1")
    assert context == [{"role": "user", "content": "Hi"}]
    mem.close()


def test_persistence_across_instances(tmp_path):
    db = tmp_path / "memory.db"
    mem1 = Memory(db)
    mem1.add_message("s1", "user", "persisted message")
    mem1.set_fact("key", "value")
    mem1.close()

    mem2 = Memory(db)
    assert mem2.get_history("s1")[0]["content"] == "persisted message"
    assert mem2.get_fact("key") == "value"
    mem2.close()
