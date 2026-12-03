import httpx
import pytest
from openai import PermissionDeniedError, RateLimitError

from mini_agent.video.provider_resilience import DependencyFailure, ProviderCircuits, classify


def test_circuit_is_per_service_and_allows_only_one_recovery_probe():
    now = [10.0]
    circuits = ProviderCircuits(clock=lambda: now[0])
    first = ("provider", "editor")
    second = ("provider", "a-different-model")
    for _ in range(3):
        circuits.finish(first, circuits.enter(first), outcome="transient")
    with pytest.raises(DependencyFailure, match="熔断"):
        circuits.enter(first)
    circuits.finish(second, circuits.enter(second), outcome="success")

    now[0] += 61
    probe = circuits.enter(first)
    with pytest.raises(DependencyFailure, match="正在检查"):
        circuits.enter(first)
    circuits.finish(first, probe, outcome="neutral")  # Cancelled probe is retriable.
    circuits.finish(first, circuits.enter(first), outcome="success")
    assert circuits.states[first].failures == 0


def test_model_error_display_never_includes_provider_error_body():
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    limited = RateLimitError("private response payload", response=httpx.Response(
        429, request=request, headers={"Retry-After": "90"}), body={})
    forbidden = PermissionDeniedError("private response payload",
        response=httpx.Response(403, request=request), body={})
    rate_error, transient, delay = classify(limited)
    access_error, access_transient, _ = classify(forbidden)
    assert rate_error.code == "model_rate_limit" and transient and delay == 90
    assert access_error.code == "model_access" and not access_transient
    assert "private" not in str(rate_error) + str(access_error)
