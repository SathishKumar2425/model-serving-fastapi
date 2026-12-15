# Study notes - questions you should be able to answer about this repo

Say the answers out loud. If one feels shaky, open the file named in the question.

1. **Why separate `train.py` from `app.py`?**
   Training is slow, rare and CPU-heavy; serving is fast and constant. Separating them means the API starts in milliseconds, can be scaled independently, and the model can be retrained without touching service code.

2. **What does Pydantic actually buy you here?** (`app.py`)
   Typed, validated request bodies. Wrong types or out-of-range values (negative tenure, a string where a number belongs) are rejected with a 422 before your model code runs, and the OpenAPI docs are generated from the same schema.

3. **Why does an unknown category not break the model?** (`train.py`)
   `OneHotEncoder(handle_unknown="ignore")` maps unseen values to an all-zero block instead of raising. `test_app.py` covers this case because it is the most common failure mode for tabular models in production.

4. **What is the difference between a 400, a 422 and a 500 here?**
   422 means the request failed validation (bad or missing fields). 400 means the request was well-formed but the record could not be scored. 500 would mean the service itself is broken - you should almost never return that deliberately.

5. **Where does the 0.5 threshold come from, and why is it often wrong?**
   It is a default. The right threshold comes from the cost of a false positive (an unnecessary retention offer) versus a false negative (a lost customer). With a 26.5% base rate, 0.5 is usually too conservative for churn.

6. **How would you make this production-ready?**
   Authentication and rate limiting at the gateway, structured request/response logging, latency and error-rate metrics, a model version in the response, health and readiness probes, and a rollback path to the previous artifact.

7. **What is the difference between liveness and readiness?**
   Liveness asks "is the process alive" - restart it if not. Readiness asks "can it serve traffic" - a pod that is still loading the model is alive but not ready, and should not receive requests.

8. **Why is in-process latency not the same as API latency?**
   `TestClient` calls the app directly: no TCP, no HTTP parsing, no network hop. Real latency adds serialization, connection setup and queueing. Benchmark the deployed service, not just the function.

9. **How would you handle 100x the traffic?**
   Batch requests, run multiple workers behind a load balancer, cache frequent identical inputs, and move to a model server (BentoML, TorchServe, Triton) that manages batching and model versions. The model itself is not the bottleneck at 4 ms per record.

10. **What would you monitor after launch?**
    Prediction distribution (a sudden shift to one class usually means bad input), feature drift against training data, error rate, p95 latency, and - once labels arrive - realised accuracy against the offline estimate.
