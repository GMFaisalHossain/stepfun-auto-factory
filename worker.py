import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = os.environ.get("STEPFUN_BASE_URL", "https://api.stepfun.ai/step_plan/v1").rstrip("/")
API_KEY = os.environ.get("STEPFUN_API_KEY", "").strip()
TASKS_FILE = Path("tasks.json")
OUTPUT_DIR = Path("output")
MAX_RUNTIME_SEC = int(os.environ.get("MAX_RUNTIME_MINUTES", "300")) * 60
DELAY_BETWEEN_TASKS_SEC = int(os.environ.get("TASK_DELAY_SEC", "5"))

SYSTEM_PROMPT = """You are a senior software engineer and product designer.
Return ONLY a single valid JSON object (no markdown fences or commentary outside JSON) using this schema:
{
  "summary": "Short description of what was built and how to run it",
  "files": [
    {
      "path": "relative/path/to/file.ext",
      "content": "full file source code or text"
    }
  ]
}
Rules:
- Every file must be complete, production-ready, and self-contained (include README.md).
- Use clean relative paths only (never start with '/' or use '..')."""


def extract_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("Response did not contain valid JSON.")


def call_stepfun(prompt: str, model: str, reasoning_effort: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "StepFun-GitHub-Actions-Worker/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def safe_write_files(project_dir: Path, files: list) -> int:
    written = 0
    root = project_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)

    for item in files:
        rel = str(item.get("path", "")).replace("\\", "/").lstrip("/")
        content = str(item.get("content", ""))
        if not rel or ".." in Path(rel).parts:
            continue
        target = (root / rel).resolve()
        if not str(target).startswith(str(root)):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        written += 1
    return written


def save_tasks(tasks: list) -> None:
    TASKS_FILE.write_text(json.dumps(tasks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    if not API_KEY:
        raise SystemExit("STEPFUN_API_KEY is not set.")
    if not TASKS_FILE.exists():
        print("No tasks.json found. Exiting.")
        return

    tasks = json.loads(TASKS_FILE.read_text(encoding="utf-8"))
    started = time.time()

    for task in tasks:
        if task.get("status") != "pending":
            continue
        if time.time() - started > MAX_RUNTIME_SEC:
            print("Approaching workflow time limit; stopping cleanly so progress is saved.")
            break

        task_id = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(task.get("id", f"task-{int(time.time())}"))).strip("-")
        model = task.get("model", "step-3.7-flash")
        effort = task.get("reasoning_effort", "low")
        max_tokens = max(8192, int(task.get("max_tokens", 16384)))

        print(f"Processing [{task_id}] with {model} (effort={effort}, max_tokens={max_tokens})...")
        try:
            data = call_stepfun(task["prompt"], model, effort, max_tokens)
            choice = (data.get("choices") or [{}])[0]
            finish_reason = choice.get("finish_reason", "")
            content = (choice.get("message") or {}).get("content", "") or ""

            if (not content or finish_reason == "length") and max_tokens < 32768:
                print(f"Retrying [{task_id}] with max_tokens=32768 (finish_reason={finish_reason})...")
                data = call_stepfun(task["prompt"], model, "low", 32768)
                choice = (data.get("choices") or [{}])[0]
                content = (choice.get("message") or {}).get("content", "") or ""

            parsed = extract_json(content)
            files = parsed.get("files") or []
            if not files:
                raise ValueError("Model returned 0 files.")

            project_dir = OUTPUT_DIR / task_id
            count = safe_write_files(project_dir, files)
            (project_dir / "_meta.json").write_text(
                json.dumps(
                    {
                        "id": task_id,
                        "model": data.get("model", model),
                        "usage": data.get("usage", {}),
                        "summary": parsed.get("summary", ""),
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            task["status"] = "done"
            task["files_written"] = count
            task.pop("error", None)
            save_tasks(tasks)
            print(f"Done [{task_id}] -> {count} files written.")

        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", errors="ignore")[:300]
            print(f"HTTP {err.code} on [{task_id}]: {body}")
            if err.code in (401, 402, 403, 429):
                print("Quota/rate/auth stop signal received; leaving task pending and exiting cleanly.")
                break
            task["status"] = "failed"
            task["error"] = f"HTTP {err.code}: {body}"
            save_tasks(tasks)

        except Exception as exc:
            print(f"Error on [{task_id}]: {exc}")
            task["status"] = "failed"
            task["error"] = str(exc)
            save_tasks(tasks)

        time.sleep(DELAY_BETWEEN_TASKS_SEC)


if __name__ == "__main__":
    main()
