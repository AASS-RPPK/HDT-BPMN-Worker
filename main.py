"""
HDT BPMN Worker
===============
External task worker for the Camunda 7 'ai_feedback_workflow' process.

Handles all service tasks by calling the relevant HDT microservices directly
(bypassing the API Gateway to avoid token requirements inside Docker).

Topics handled
--------------
retrieve-ai-chatbot   → POST  ai-agent:8003/models/chatbot
record-feedback       → POST  active-learning:8006/feedback
collect-data          → GET   active-learning:8006/feedback
refine-dataset        → simulated preprocessing step
run-training          → POST  active-learning:8006/models/annotation/train
deploy-model          → POST  active-learning:8006/models/annotation/deploy
"""
from __future__ import annotations

import json
import logging
import os
import time
import threading
from typing import Any

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CAMUNDA_URL = os.getenv("CAMUNDA_URL", "http://camunda:8080/engine-rest")
AI_AGENT_URL = os.getenv("AI_AGENT_URL", "http://ai-agent:8003")
ACTIVE_LEARNING_URL = os.getenv("ACTIVE_LEARNING_URL", "http://active-learning:8006")

WORKER_ID = "hdt-bpmn-worker"
LOCK_DURATION_MS = 60_000   # 60 seconds
POLL_INTERVAL_S = 3         # polling frequency when there are no tasks
LONG_POLL_MS = 10_000       # server-side long-poll timeout

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("hdt-bpmn-worker")

# ---------------------------------------------------------------------------
# Camunda REST helpers
# ---------------------------------------------------------------------------

def _fetch_and_lock(topic: str) -> list[dict]:
    """Fetch and lock up to 1 external task for the given topic."""
    try:
        resp = requests.post(
            f"{CAMUNDA_URL}/external-task/fetchAndLock",
            json={
                "workerId": WORKER_ID,
                "maxTasks": 1,
                "asyncResponseTimeout": LONG_POLL_MS,
                "topics": [
                    {
                        "topicName": topic,
                        "lockDuration": LOCK_DURATION_MS,
                    }
                ],
            },
            timeout=LONG_POLL_MS / 1000 + 5,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        log.debug("fetchAndLock(%s) error: %s", topic, exc)
        return []


def _complete(task_id: str, variables: dict[str, Any] | None = None) -> None:
    payload: dict[str, Any] = {"workerId": WORKER_ID}
    if variables:
        payload["variables"] = variables
    try:
        resp = requests.post(
            f"{CAMUNDA_URL}/external-task/{task_id}/complete",
            json=payload,
            timeout=10,
        )
        resp.raise_for_status()
        log.info("Task %s completed.", task_id)
    except Exception as exc:
        log.error("Failed to complete task %s: %s", task_id, exc)


def _fail(task_id: str, message: str, retries: int = 2) -> None:
    try:
        requests.post(
            f"{CAMUNDA_URL}/external-task/{task_id}/failure",
            json={
                "workerId": WORKER_ID,
                "errorMessage": message,
                "retries": retries,
                "retryTimeout": 10_000,
            },
            timeout=10,
        )
    except Exception as exc:
        log.error("Failed to report failure for task %s: %s", task_id, exc)


def _var(task: dict, name: str, default: Any = None) -> Any:
    """Extract a variable value from a fetched task."""
    variables = task.get("variables") or {}
    entry = variables.get(name) or {}
    return entry.get("value", default)


def _str_var(value: Any) -> dict:
    return {"value": str(value), "type": "String"}


def _bool_var(value: bool) -> dict:
    return {"value": bool(value), "type": "Boolean"}


def _int_var(value: int) -> dict:
    return {"value": int(value), "type": "Integer"}

# ---------------------------------------------------------------------------
# Task handlers
# ---------------------------------------------------------------------------

def handle_retrieve_ai_chatbot(task: dict) -> None:
    """Call AI Agent and store the response in process variables."""
    task_id = task["id"]
    message = _var(task, "userMessage", "Please explain the AI prediction for this case.")
    conversation_id = _var(task, "conversationId")

    log.info("[retrieve-ai-chatbot] task=%s message='%s'", task_id, message[:80])
    try:
        body: dict[str, Any] = {"message": message}
        if conversation_id:
            body["conversation_id"] = conversation_id

        resp = requests.post(
            f"{AI_AGENT_URL}/models/chatbot",
            json=body,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()

        # Normalise response across potential API shapes
        reply = str(
            data.get("ai_message", {}).get("content")
            or data.get("reply")
            or data.get("response")
            or data.get("content")
            or json.dumps(data)
        )
        new_conv_id = str(data.get("conversation_id") or conversation_id or "")

        _complete(task_id, {
            "aiResponse": _str_var(reply),
            "conversationId": _str_var(new_conv_id),
        })
    except Exception as exc:
        log.error("[retrieve-ai-chatbot] error: %s", exc)
        _fail(task_id, f"AI Agent call failed: {exc}")


def handle_record_feedback(task: dict) -> None:
    """Submit structured feedback to the Active Learning service."""
    task_id = task["id"]
    case_id = _var(task, "caseId", "")
    slide_id = _var(task, "slideId", "")
    feedback_text = _var(task, "feedbackText", "")
    revised_annotation = _var(task, "revisedAnnotation", "")

    log.info("[record-feedback] task=%s caseId=%s", task_id, case_id)
    try:
        form_data = {}
        if case_id:
            form_data["caseId"] = case_id
        if slide_id:
            form_data["slideId"] = slide_id
        if feedback_text:
            form_data["text"] = feedback_text
        if revised_annotation:
            form_data["revisedAnnotation"] = revised_annotation

        resp = requests.post(
            f"{ACTIVE_LEARNING_URL}/feedback",
            data=form_data,
            timeout=15,
        )
        resp.raise_for_status()
        feedback_id = str(resp.json().get("id", ""))
        _complete(task_id, {"feedbackId": _str_var(feedback_id)})
    except Exception as exc:
        log.error("[record-feedback] error: %s", exc)
        _fail(task_id, f"Record feedback failed: {exc}")


def handle_collect_data(task: dict) -> None:
    """Retrieve the full feedback queue from Active Learning."""
    task_id = task["id"]
    log.info("[collect-data] task=%s", task_id)
    try:
        resp = requests.get(f"{ACTIVE_LEARNING_URL}/feedback", timeout=15)
        resp.raise_for_status()
        items = resp.json()
        count = len(items) if isinstance(items, list) else 0
        log.info("[collect-data] collected %d feedback items", count)
        _complete(task_id, {"feedbackCount": _int_var(count)})
    except Exception as exc:
        log.error("[collect-data] error: %s", exc)
        _fail(task_id, f"Collect data failed: {exc}")


def handle_refine_dataset(task: dict) -> None:
    """Simulate annotation dataset refinement/preprocessing."""
    task_id = task["id"]
    log.info("[refine-dataset] task=%s (simulated)", task_id)
    time.sleep(1.5)  # Simulate processing time
    _complete(task_id, {"datasetRefined": _bool_var(True)})


def handle_run_training(task: dict) -> None:
    """Trigger model training via Active Learning service."""
    task_id = task["id"]
    log.info("[run-training] task=%s", task_id)
    try:
        resp = requests.post(
            f"{ACTIVE_LEARNING_URL}/models/annotation/train",
            json={"mode": "active-learning", "epochs": 3, "learningRate": 0.0001, "batchSize": 8},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        job_id = str(data.get("jobId") or data.get("id") or "")
        model_version = str(data.get("modelVersion") or data.get("version") or "")
        log.info("[run-training] jobId=%s modelVersion=%s", job_id, model_version)
        _complete(task_id, {
            "trainingJobId": _str_var(job_id),
            "trainedModelVersion": _str_var(model_version),
        })
    except Exception as exc:
        log.error("[run-training] error: %s", exc)
        _fail(task_id, f"Training failed: {exc}")


def handle_deploy_model(task: dict) -> None:
    """Deploy or rollback the model via Active Learning service."""
    task_id = task["id"]
    action = _var(task, "deployAction", "deploy")
    model_version = _var(task, "trainedModelVersion", "")

    log.info("[deploy-model] task=%s action=%s version=%s", task_id, action, model_version)
    try:
        body: dict[str, Any] = {"action": action}
        if model_version:
            body["modelVersion"] = model_version

        resp = requests.post(
            f"{ACTIVE_LEARNING_URL}/models/annotation/deploy",
            json=body,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        deployed_version = str(data.get("currentVersion") or data.get("version") or model_version)
        log.info("[deploy-model] deployed version=%s", deployed_version)
        _complete(task_id, {
            "deployedModelVersion": _str_var(deployed_version),
            "deployOutcome": _str_var(action),
        })
    except Exception as exc:
        log.error("[deploy-model] error: %s", exc)
        _fail(task_id, f"Deploy failed: {exc}")


# ---------------------------------------------------------------------------
# Topic → handler mapping
# ---------------------------------------------------------------------------

HANDLERS = {
    "retrieve-ai-chatbot": handle_retrieve_ai_chatbot,
    "record-feedback":     handle_record_feedback,
    "collect-data":        handle_collect_data,
    "refine-dataset":      handle_refine_dataset,
    "run-training":        handle_run_training,
    "deploy-model":        handle_deploy_model,
}

# ---------------------------------------------------------------------------
# Worker loop per topic
# ---------------------------------------------------------------------------

def _topic_worker(topic: str) -> None:
    handler = HANDLERS[topic]
    log.info("Started worker thread for topic '%s'", topic)
    while True:
        tasks = _fetch_and_lock(topic)
        for task in tasks:
            try:
                handler(task)
            except Exception as exc:
                log.exception("Unhandled error in handler for topic '%s': %s", topic, exc)
                _fail(task.get("id", "unknown"), f"Unhandled worker error: {exc}")
        if not tasks:
            time.sleep(POLL_INTERVAL_S)


# ---------------------------------------------------------------------------
# Startup – wait for Camunda
# ---------------------------------------------------------------------------

def _wait_for_camunda(max_retries: int = 60, delay: float = 5.0) -> None:
    log.info("Waiting for Camunda at %s …", CAMUNDA_URL)
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(f"{CAMUNDA_URL}/engine", timeout=5)
            if resp.ok:
                log.info("Camunda is ready (attempt %d).", attempt)
                return
        except Exception:
            pass
        log.info("Camunda not ready yet (attempt %d/%d), retrying in %.0fs …", attempt, max_retries, delay)
        time.sleep(delay)
    raise RuntimeError(f"Camunda did not become ready after {max_retries} attempts.")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _wait_for_camunda()

    threads = []
    for topic in HANDLERS:
        t = threading.Thread(target=_topic_worker, args=(topic,), daemon=True, name=f"worker-{topic}")
        t.start()
        threads.append(t)

    log.info("All %d topic workers started. Running …", len(threads))

    # Keep main thread alive
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        log.info("Shutting down.")
