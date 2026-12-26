import pytest


@pytest.fixture
def allow_permission(monkeypatch, request):
    """The caller's go-ahead is always given.

    For the suites that test what happens around a send (once per details, honest
    exits, turn races, cancel and rebook): the go-ahead itself, and how one covers
    one attempt, is tested in ``test_permission.py`` with a scripted model.
    """
    if "real_permission" in request.fixturenames:
        return  # a test of the go-ahead itself
    from superdialog.playbook.runtime import PlaybookRuntime
    from tests.playbook.test_intercept import _AllowLLM

    ask = PlaybookRuntime._permit

    async def permit(self, tools, state, **kwargs):
        scripted = self._intercept_llm
        if scripted is not None and not isinstance(scripted, _AllowLLM):
            return await ask(self, tools, state, **kwargs)
        return True

    monkeypatch.setattr(PlaybookRuntime, "_permit", permit)


@pytest.fixture
def real_permission():
    """Ask for ``allow_permission`` to leave the go-ahead alone in this test."""
