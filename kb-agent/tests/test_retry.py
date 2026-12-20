import pytest
from google.genai import errors

from kb.retry import call_with_retry, is_transient


def api_error(code):
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"message": "test", "status": "TEST"}})


def flaky(failures, error):
    state = {"calls": 0}

    def fn():
        state["calls"] += 1
        if state["calls"] <= failures:
            raise error
        return "ok"

    return fn, state


@pytest.mark.parametrize("code", [429, 500, 502, 503, 504])
def test_transient_codes_are_recognized(code):
    assert is_transient(api_error(code))


@pytest.mark.parametrize("error", [api_error(400), api_error(401), api_error(404),
                                   ValueError("x"), ConnectionError("x")])
def test_other_errors_are_not_transient(error):
    assert not is_transient(error)


def test_retries_with_exponential_backoff_then_succeeds():
    fn, state = flaky(2, api_error(503))
    delays = []
    assert call_with_retry(fn, attempts=5, base_delay=2.0, sleep=delays.append) == "ok"
    assert state["calls"] == 3 and delays == [2.0, 4.0]


def test_gives_up_after_the_last_attempt():
    fn, state = flaky(10, api_error(503))
    with pytest.raises(errors.ServerError):
        call_with_retry(fn, attempts=3, sleep=lambda s: None)
    assert state["calls"] == 3


def test_non_transient_error_is_raised_immediately():
    fn, state = flaky(10, api_error(400))
    with pytest.raises(errors.ClientError):
        call_with_retry(fn, sleep=lambda s: None)
    assert state["calls"] == 1


def test_rate_limit_is_retried():
    fn, state = flaky(1, api_error(429))
    assert call_with_retry(fn, sleep=lambda s: None) == "ok" and state["calls"] == 2
