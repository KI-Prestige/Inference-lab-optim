# Inference Lab Monitoring

Prometheus scrape config, alert rules, and Grafana dashboard for the L4 pilot stack.

- `prometheus.yml`: scrapes both `gateway:8080/metrics` and `vllm:8000/metrics` every 5 seconds.
- `alerts.yml`: alert thresholds grounded in Notebook 08 saturation measurements (`KV > 80%`, preemptions > 0, p95 TTFT > 2 s, p95 E2E > 15 s).
- `grafana_dashboard.json`: import directly in Grafana (**Dashboards → New → Import**) pointing at your Prometheus datasource.
