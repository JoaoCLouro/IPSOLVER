import json
import shutil
import subprocess
from pathlib import Path

import pytest

FOLDER_NAME = "tmp_project"
BUILD_SANDBOX = ["compose", "build", "sandbox"]
SERVE_SANDBOX = ["compose", "up", "-d", "sandbox"]
COMPOSE_FILE = "docker-compose.yaml"


def serve_service(service: str) -> str:
    """Build and run the sandbox service, returning its container ID."""
    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise RuntimeError("Docker binary not found")

    compose_file = Path(COMPOSE_FILE)
    if not compose_file.is_file():
        raise FileNotFoundError(f"Compose file {COMPOSE_FILE} not found")

    build_result = subprocess.run(
        [docker_bin, *BUILD_SANDBOX],
        cwd=compose_file.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    if build_result.returncode != 0:
        raise RuntimeError(
            f"Failed to build compose service (exit {build_result.returncode}):\n"
            f"{build_result.stderr.strip()}"
        )

    serve_result = subprocess.run(
        [
            docker_bin,
            *SERVE_SANDBOX,
            "--wait",
            "--wait-timeout",
            "60",
            "--remove-orphans",
        ],
        cwd=compose_file.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    if serve_result.returncode != 0:
        raise RuntimeError(
            f"Failed to start compose service (exit {serve_result.returncode}):\n"
            f"{serve_result.stderr.strip()}"
        )

    ps_result = subprocess.run(
        [docker_bin, "compose", "-f", str(compose_file), "ps", "-q", service],
        cwd=compose_file.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    container_ids = ps_result.stdout.strip().splitlines()
    if ps_result.returncode != 0 or not container_ids:
        raise RuntimeError(
            f"Started compose service {service!r}, but could not retrieve its container ID:\n"
            f"{ps_result.stderr.strip()}"
        )

    return container_ids[0]


def destroy_service(service: str, container_id: str) -> str:
    """Stop and remove a specific Compose container without touching images."""
    if not container_id.strip():
        raise ValueError("container_id must be a non-empty string.")

    inspect = subprocess.run(
        [
            "docker",
            "inspect",
            "--format",
            '{{index .Config.Labels "com.docker.compose.service"}}',
            container_id,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if inspect.returncode != 0:
        raise RuntimeError(
            f"Container {container_id!r} not found: {inspect.stderr.strip()}"
        )

    actual_service = inspect.stdout.strip()
    if actual_service != service:
        raise ValueError(
            f"Container {container_id!r} belongs to service "
            f"{actual_service!r}, not {service!r}."
        )

    rm = subprocess.run(
        ["docker", "rm", "-f", container_id],
        capture_output=True,
        text=True,
        check=False,
    )
    if rm.returncode != 0:
        raise RuntimeError(
            f"Failed to remove container {container_id!r}: {rm.stderr.strip()}"
        )
    return container_id


def is_compose_service_alive(service: str) -> bool:
    """Return True if the compose service is running (and healthy if a healthcheck exists)."""
    result = subprocess.run(
        ["docker", "compose", "-f", COMPOSE_FILE, "ps", "--format", "json", service],
        cwd=Path(COMPOSE_FILE).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return False

    for line in result.stdout.strip().splitlines():
        container = json.loads(line)
        state = container.get("State", "").lower()
        health = container.get("Health", "").lower()
        if state == "running" and health in ("", "healthy"):
            return True

    return False


def insert_folder_into_sandbox(container_id: str) -> None:
    """Insert /workspace/tmp_project into the running sandbox container."""
    if not is_compose_service_alive("sandbox"):
        raise RuntimeError("Sandbox service not alive")

    result = subprocess.run(
        ["docker", "exec", container_id, "mkdir", "-p", f"/workspace/{FOLDER_NAME}"],
        cwd=Path(COMPOSE_FILE).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to create {FOLDER_NAME} in workspace: {result.stderr.strip()}"
        )


def call_export() -> bool:
    """Run export mode and check if the extracted folder exists at the project root."""
    if not is_compose_service_alive("sandbox"):
        raise RuntimeError("Sandbox not alive to export")

    result = subprocess.run(
        ["./runner.sh", "export"],
        cwd=Path(COMPOSE_FILE).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Failed to export workspace: {result.stderr.strip()}")

    exported_path = Path(COMPOSE_FILE).parent / FOLDER_NAME
    return exported_path.is_dir()


@pytest.mark.xfail(
    reason="Export expects the extracted contents to be at the same level as this root but they are under the top level folder"
)
def test_export_extracts_directory_from_workspace() -> None:
    container_id = None
    exported_path = Path(COMPOSE_FILE).parent / FOLDER_NAME

    try:
        container_id = serve_service("sandbox")
        insert_folder_into_sandbox(container_id)
        assert call_export()
    finally:
        if container_id:
            destroy_service("sandbox", container_id)
        if exported_path.exists():
            shutil.rmtree(exported_path)
