"""Lightweight Prometheus text-format metrics collector for the gateway."""

from collections import defaultdict
from threading import Lock


TTFT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
E2E_BUCKETS = (0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0)


def _esc(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class Histogram:
    def __init__(self, buckets: tuple[float, ...]):
        self.buckets = buckets
        self.counts = [0] * (len(buckets) + 1)
        self.sum = 0.0
        self.count = 0

    def observe(self, value: float):
        self.sum += value
        self.count += 1
        for idx, bound in enumerate(self.buckets):
            if value <= bound:
                self.counts[idx] += 1
        self.counts[-1] += 1


class GatewayMetrics:
    def __init__(self):
        self._lock = Lock()
        self.in_flight: dict[str, int] = defaultdict(int)
        self.requests_total: dict[tuple[str, str, int], int] = defaultdict(int)
        self.slo_qualifying: dict[str, int] = defaultdict(int)
        self.slo_missed: dict[str, int] = defaultdict(int)
        self.tokens_total: dict[tuple[str, str, str], int] = defaultdict(int)
        self.cost_usd_total: dict[tuple[str, str], float] = defaultdict(float)
        self.rate_limited_total: dict[tuple[str, str], int] = defaultdict(int)
        self.ttft_hist: dict[str, Histogram] = defaultdict(lambda: Histogram(TTFT_BUCKETS))
        self.e2e_hist: dict[str, Histogram] = defaultdict(lambda: Histogram(E2E_BUCKETS))

    def inc_in_flight(self, model: str, delta: int):
        with self._lock:
            self.in_flight[model] = max(0, self.in_flight[model] + delta)

    def record_rejection(self, user_id: str, reason: str, status_code: int, model: str = "unknown"):
        with self._lock:
            self.rate_limited_total[(user_id, reason)] += 1
            self.requests_total[(model, user_id, status_code)] += 1

    def record_completion(
        self, *, model: str, user_id: str, status_code: int,
        input_tokens: int, output_tokens: int,
        ttft_ms: float | None, e2e_ms: float | None,
        meets_slo: bool, cost_usd: float,
    ):
        with self._lock:
            self.requests_total[(model, user_id, status_code)] += 1
            if status_code == 200:
                if meets_slo:
                    self.slo_qualifying[model] += 1
                else:
                    self.slo_missed[model] += 1
                self.tokens_total[(model, user_id, "input")] += input_tokens
                self.tokens_total[(model, user_id, "output")] += output_tokens
                self.cost_usd_total[(model, user_id)] += cost_usd
                if ttft_ms is not None:
                    self.ttft_hist[model].observe(ttft_ms / 1000.0)
                if e2e_ms is not None:
                    self.e2e_hist[model].observe(e2e_ms / 1000.0)

    def render_prometheus(self) -> str:
        lines = []
        with self._lock:
            lines.append("# TYPE gateway_requests_in_flight gauge")
            for model, val in sorted(self.in_flight.items()):
                lines.append(f'gateway_requests_in_flight{{model="{_esc(model)}"}} {val}')

            lines.append("# TYPE gateway_requests_total counter")
            for (model, user, status), val in sorted(self.requests_total.items()):
                lines.append(f'gateway_requests_total{{model="{_esc(model)}",user="{_esc(user)}",status="{status}"}} {val}')

            lines.append("# TYPE gateway_slo_qualifying_total counter")
            for model, val in sorted(self.slo_qualifying.items()):
                lines.append(f'gateway_slo_qualifying_total{{model="{_esc(model)}"}} {val}')

            lines.append("# TYPE gateway_slo_missed_total counter")
            for model, val in sorted(self.slo_missed.items()):
                lines.append(f'gateway_slo_missed_total{{model="{_esc(model)}"}} {val}')

            lines.append("# TYPE gateway_tokens_total counter")
            for (model, user, direction), val in sorted(self.tokens_total.items()):
                lines.append(f'gateway_tokens_total{{model="{_esc(model)}",user="{_esc(user)}",direction="{direction}"}} {val}')

            lines.append("# TYPE gateway_estimated_cost_usd_total counter")
            for (model, user), val in sorted(self.cost_usd_total.items()):
                lines.append(f'gateway_estimated_cost_usd_total{{model="{_esc(model)}",user="{_esc(user)}"}} {val:.8f}')

            lines.append("# TYPE gateway_rate_limited_total counter")
            for (user, reason), val in sorted(self.rate_limited_total.items()):
                lines.append(f'gateway_rate_limited_total{{user="{_esc(user)}",reason="{_esc(reason)}"}} {val}')

            for metric_name, hist_map in (("gateway_ttft_seconds", self.ttft_hist), ("gateway_e2e_seconds", self.e2e_hist)):
                lines.append(f"# TYPE {metric_name} histogram")
                for model, hist in sorted(hist_map.items()):
                    m = _esc(model)
                    for bound, count in zip(hist.buckets, hist.counts[:-1]):
                        lines.append(f'{metric_name}_bucket{{model="{m}",le="{bound}"}} {count}')
                    lines.append(f'{metric_name}_bucket{{model="{m}",le="+Inf"}} {hist.counts[-1]}')
                    lines.append(f'{metric_name}_sum{{model="{m}"}} {hist.sum:.6f}')
                    lines.append(f'{metric_name}_count{{model="{m}"}} {hist.count}')
        return "\n".join(lines) + "\n"
