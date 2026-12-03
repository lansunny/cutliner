"""Process-local availability protection for the editing Agent's chat provider."""

from contextvars import ContextVar
from dataclasses import dataclass
import math
from threading import Lock
import time

from openai import APIConnectionError, APIError, APITimeoutError


class DependencyFailure(RuntimeError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def classify(error):
    status = getattr(error, "status_code", None)
    if isinstance(error, (APITimeoutError, TimeoutError)):
        return DependencyFailure("model_timeout", "对话模型请求超时；已保留修改，请稍后重试"), True, 0
    if status == 429:
        try:
            retry_after = float(error.response.headers.get("Retry-After", 0))
        except (AttributeError, TypeError, ValueError):
            retry_after = 0
        wait = min(300, retry_after) if math.isfinite(retry_after) and retry_after > 0 else 0
        return DependencyFailure("model_rate_limit", "对话模型限流或配额不足（429）；请稍后重试"), True, wait
    if isinstance(status, int) and 500 <= status <= 599:
        return DependencyFailure("model_upstream", f"对话模型服务暂不可用（HTTP {status}）；请稍后重试"), True, 0
    if isinstance(error, APIConnectionError):
        return DependencyFailure("model_connection", "无法连接对话模型服务；请检查网络后重试"), True, 0
    if status in (401, 403):
        return DependencyFailure("model_access", "对话模型拒绝访问；请检查模型权限和 API 配置"), False, 0
    if isinstance(error, APIError):
        return DependencyFailure("model_request", "对话模型未接受本次请求；请检查配置或调整指令"), False, 0
    raise TypeError("Unexpected provider failure type")


@dataclass
class Circuit:
    failures: int = 0
    until: float = 0
    probing: bool = False
    generation: int = 0


class ProviderCircuits:
    def __init__(self, *, threshold=3, cooldown=60, clock=time.monotonic):
        self.threshold, self.cooldown, self.clock = threshold, cooldown, clock
        self.states = {}
        self.lock = Lock()

    def enter(self, key):
        with self.lock:
            state = self.states.setdefault(key, Circuit())
            remaining = state.until - self.clock()
            if remaining > 0 or state.probing:
                reason = f"约 {math.ceil(remaining)} 秒后可重试" if remaining > 0 else "正在检查服务是否恢复，请稍后重试"
                raise DependencyFailure("model_circuit_open", f"对话模型服务触发熔断；{reason}")
            if state.until:
                state.probing = True
            return state.generation

    def finish(self, key, ticket, *, outcome, retry_after=0):
        with self.lock:
            state = self.states[key]
            if state.generation != ticket:
                return
            probing = state.probing
            state.probing = False
            if outcome == "success":
                state.failures, state.until = 0, 0
                if probing:
                    state.generation += 1
            elif outcome == "transient":
                state.failures += 1
                if probing or state.failures >= self.threshold or retry_after:
                    state.until = self.clock() + max(self.cooldown, retry_after)
                    state.generation += 1
            elif outcome == "permanent" and not probing:
                # Preserve the original 4xx diagnosis, never open the availability circuit for it.
                state.failures = 0
            elif probing:
                # Cancellation or 4xx didn't establish recovery; allow another explicit probe.
                state.generation += 1


provider_circuits = ContextVar("studio_provider_circuits", default=ProviderCircuits())
