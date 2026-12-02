# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The evaluator sandbox's only way out: an egress proxy that tunnels HTTPS to hosts the platform lists.

The sandbox has no network of its own. For one evaluation the validator

1. writes the platform's allowlist (``GET /v1/validator/egress``) into the job directory as a Squid ACL file,
2. creates a private ``--internal`` Docker network (no gateway, and the embedded DNS does not forward to the
   outside), and starts the egress proxy image on the uplink network,
3. connects the proxy to the private network under the alias ``egress-proxy``,
4. runs the sandbox on the private network only, with ``http_proxy``/``https_proxy`` pointing at the proxy,

and removes the proxy and the network when the evaluation ends. The proxy allows ``CONNECT <host>:443`` for listed
hosts and nothing else (the image's ``squid.conf`` also refuses IP literals and private addresses). An empty list,
an unreadable list or an operator-chosen ``sandbox.network`` keeps ``--network none`` or the operator's network:
nothing here ever widens the network on its own. Everything that goes wrong is a ``Deferred``: never the miner's.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from unidroid_subnet.config import Config
from unidroid_subnet.errors import Deferred

log = logging.getLogger(__name__)

PROXY_PORT = 3128
PROXY_ALIAS = "egress-proxy"
PROXY_PREFIX = "unidroid-egress-"
NETWORK_PREFIX = "unidroid-egressnet-"
ALLOWLIST_NAME = "allowed.txt"
READY_TIMEOUT_S = 60.0
LOG_TAIL_LINES = 2000

_LABEL = r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?"
_ENTRY = re.compile(rf"^(\*\.)?{_LABEL}(\.{_LABEL})+$")
# The platform refuses these too. Checked again here so a wrong list can never open a shared host to the sandbox.
_NEVER = frozenset({"amazonaws.com", "cloudfront.net", "s3.amazonaws.com", "github.io", "githubusercontent.com",
                    "googleapis.com", "storage.googleapis.com", "azureedge.net", "blob.core.windows.net",
                    "herokuapp.com", "workers.dev", "pages.dev", "netlify.app", "vercel.app", "ngrok.io"})
_DENIED = re.compile(r"TCP_DENIED\S*\s+(\S+)\s+(\S+)")


def clean_entries(hosts: list[str]) -> tuple[list[str], list[str]]:
    """``(accepted, refused)``. Accepted entries are sorted, unique and safe to write into an ACL file."""
    accepted: set[str] = set()
    refused: list[str] = []
    for raw in hosts:
        entry = raw.strip().lower() if isinstance(raw, str) else ""
        base = entry[2:] if entry.startswith("*.") else entry
        ok = _ENTRY.fullmatch(entry) is not None and base not in _NEVER and len(entry) <= 253
        if ok:
            try:
                ipaddress.ip_address(base)
            except ValueError:
                pass
            else:
                ok = False
        if ok and entry.startswith("*.") and any(base == n or base.endswith("." + n) for n in _NEVER):
            ok = False
        if ok:
            accepted.add(entry)
        else:
            refused.append(str(raw)[:80])
    return sorted(accepted), refused


def acl_text(entries: list[str]) -> str:
    """The Squid ``dstdomain`` file: ``host`` is exact, ``.host`` is the host and every subdomain.

    Squid rejects an entry that a ``.host`` entry already covers, so those are dropped (they allow nothing more).
    """
    wildcards = [e[2:] for e in entries if e.startswith("*.")]
    lines: list[str] = []
    for entry in entries:
        if entry.startswith("*."):
            base = entry[2:]
            if not any(base.endswith("." + other) for other in wildcards):  # a wider wildcard already covers it
                lines.append("." + base)
        elif not any(entry == base or entry.endswith("." + base) for base in wildcards):
            lines.append(entry)
    return "\n".join(lines) + "\n"


def denied_targets(proxy_log: str) -> list[str]:
    """The ``host:port`` of every request the proxy refused, from its access log. Sorted, unique."""
    found: set[str] = set()
    for line in proxy_log.splitlines():
        match = _DENIED.search(line)
        if match is None:
            continue
        target = match.group(2)
        if "://" in target:
            parts = urlsplit(target)
            target = parts.netloc or target
        found.add(target[:200])
    return sorted(found)


def target_host(target: str) -> str | None:
    """The lowercase host name of a ``denied_targets`` entry (``host:443`` or ``host``), or None."""
    try:
        return urlsplit("//" + target).hostname
    except ValueError:
        return None


def refused_hosts(proxy_log: str) -> list[tuple[str, str]]:
    """``(host, kind)`` for every refused request an admin could fix by listing the host. Sorted, unique.

    ``kind`` is ``https`` for a refused ``CONNECT host:443`` and ``http`` for a refused plain-HTTP request on port 80.
    Another port, or an IP literal, is left out: listing the host would not make the proxy allow it.
    """
    found: set[tuple[str, str]] = set()
    for line in proxy_log.splitlines():
        match = _DENIED.search(line)
        if match is None:
            continue
        method, target = match.group(1), match.group(2)
        try:
            if method == "CONNECT":
                parts, kind, port = urlsplit("//" + target), "https", 443
            else:
                parts, kind, port = urlsplit(target), "http", 80
            host, actual = parts.hostname, parts.port or port
        except ValueError:
            continue
        if host is None or actual != port:
            continue
        try:
            ipaddress.ip_address(host)
        except ValueError:
            found.add((host[:253], kind))
    return sorted(found)


@dataclass(frozen=True)
class EgressSession:
    network: str
    proxy: str
    env: dict[str, str] = field(default_factory=dict)
    entries: tuple[str, ...] = ()


def proxy_env() -> dict[str, str]:
    url = f"http://{PROXY_ALIAS}:{PROXY_PORT}"
    return {
        "http_proxy": url, "https_proxy": url, "HTTP_PROXY": url, "HTTPS_PROXY": url,
        "no_proxy": "localhost,127.0.0.1,::1", "NO_PROXY": "localhost,127.0.0.1,::1",
    }


def network_command(name: str) -> list[str]:
    return ["network", "create", "--internal", "--driver", "bridge", "--label", "ai.unidroid.egress=1", name]


def proxy_command(cfg: Config, name: str, *, image: str, allowlist_dir: str) -> list[str]:
    return [
        "run", "-d", "--name", name, "--network", cfg.sandbox.egress_uplink,
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only",
        "--memory", "256m", "--memory-swap", "256m", "--pids-limit", "256",
        "--log-opt", "max-size=20m", "--log-opt", "max-file=1",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
        "-v", f"{allowlist_dir}:/etc/egress:ro",
        image,
    ]


class Egress:
    """Starts and stops the proxy and its private network for one evaluation at a time per label."""

    def __init__(self, docker, cfg: Config, host_path: Callable[[Path], str], *,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.docker = docker
        self.cfg = cfg
        self.host_path = host_path
        self._sleep = sleep
        self._clock = clock

    def start(self, label: str, job_dir: Path, entries: list[str], note: Callable[[str], None]) -> EgressSession:
        image = self.cfg.sandbox.egress_proxy_image
        network, proxy = f"{NETWORK_PREFIX}{label}", f"{PROXY_PREFIX}{label}"
        directory = job_dir / "egress"
        directory.mkdir(parents=True, exist_ok=True)
        directory.chmod(0o755)
        allowlist = directory / ALLOWLIST_NAME
        allowlist.write_text(acl_text(entries), encoding="utf-8")
        allowlist.chmod(0o644)
        session = EgressSession(network=network, proxy=proxy, env=proxy_env(), entries=tuple(entries))
        try:
            self._ok(self.docker.run(network_command(network), timeout=60), "create the sandbox network")
            self._ok(self.docker.run(
                proxy_command(self.cfg, proxy, image=image, allowlist_dir=self.host_path(directory)), timeout=120),
                "start the egress proxy")
            self._ok(self.docker.run(
                ["network", "connect", "--alias", PROXY_ALIAS, network, proxy], timeout=60),
                "connect the egress proxy to the sandbox network")
            self._wait_ready(proxy)
        except BaseException:
            self.stop(session)
            raise
        note(f"egress proxy {proxy} on {network} allows {len(entries)} host(s): {', '.join(entries)}")
        return session

    @staticmethod
    def _ok(result, what: str) -> None:
        if result.returncode != 0:
            detail = " ".join((result.stderr or result.stdout or "").split())[:300]
            raise Deferred(f"could not {what}: {detail or 'exit ' + str(result.returncode)}")

    def _wait_ready(self, proxy: str) -> None:
        deadline = self._clock() + READY_TIMEOUT_S
        status = ""
        while True:
            result = self.docker.run(
                ["inspect", "--format", "{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}", proxy],
                timeout=60)
            parts = result.stdout.split() if result.returncode == 0 else []
            status = " ".join(parts)
            if parts and parts[0] == "running" and parts[1:] == ["healthy"]:
                return
            if not parts or parts[0] in ("exited", "dead"):
                raise Deferred(f"the egress proxy stopped before it was ready: {self.logs_of(proxy, 20).strip()[:300]}")
            if parts[1:] == ["unhealthy"]:  # the image's own healthcheck gave up: no point waiting out the deadline
                raise Deferred(f"the egress proxy is unhealthy: {self.logs_of(proxy, 20).strip()[:300]}")
            if self._clock() >= deadline:
                raise Deferred(f"the egress proxy was not healthy after {READY_TIMEOUT_S:.0f} s (state: {status}): "
                               f"{self.logs_of(proxy, 20).strip()[:300]}")
            self._sleep(1.0)

    def logs_of(self, proxy: str, tail: int = LOG_TAIL_LINES) -> str:
        result = self.docker.run(["logs", "--tail", str(tail), proxy], timeout=60)
        return (result.stdout + result.stderr) if result.returncode == 0 else ""

    def logs(self, session: EgressSession) -> str:
        return self.logs_of(session.proxy)

    def stop(self, session: EgressSession) -> None:
        """Remove the proxy and the network. Never raises: it runs in a ``finally``."""
        try:
            self.docker.remove(session.proxy)
        except Exception:
            log.warning("could not remove egress proxy %s", session.proxy)
        try:
            self.docker.run(["network", "rm", session.network], timeout=60)
        except Exception:
            log.warning("could not remove egress network %s", session.network)
