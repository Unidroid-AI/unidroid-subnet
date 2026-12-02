# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Durable outbox for evaluated outcomes (with stale-pin eviction) and bounded retry backoff."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from unidroid_subnet.models import Job, Outcome, environment_attestation

log = logging.getLogger(__name__)

BACKOFF_STEPS_S = (60, 120, 300, 300)  # short: polling is cheap, and a wrongly deferred job must come back soon
ENV_ATTESTATION_KEYS = (
    "config_sha256",
    "task_commit",
    "eval_commit",
    "sandbox_image",
    "brain_image",
)


@dataclass
class BackoffEntry:
    until: float
    attempts: int
    fingerprint: tuple = ()  # what the platform said about the job when it was deferred; a change ends the wait


def _outcome_attestation(outcome: Outcome) -> dict[str, str] | None:
    if isinstance(outcome.results, dict):
        att = outcome.results.get("attestation")
        if isinstance(att, dict):
            return {str(k): str(v) for k, v in att.items()}
    return outcome.attestation


class Outbox:
    """Persists completed outcomes until the platform accepts or permanently refuses them."""

    def __init__(self, directory: Path):
        self.dir = directory

    def _file_for(self, submission_id: int, phase: str) -> Path:
        return self.dir / f"{submission_id}-{phase}.json"

    def _path(self, outcome: Outcome) -> Path:
        return self._file_for(outcome.submission_id, outcome.phase)

    def save(self, outcome: Outcome) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self._path(outcome)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(outcome.to_json(), sort_keys=True), encoding="utf-8")
        os.replace(temp, path)

    def remove(self, outcome: Outcome) -> None:
        self._path(outcome).unlink(missing_ok=True)

    def get(self, submission_id: int, phase: str) -> Outcome | None:
        path = self._file_for(submission_id, phase)
        if not path.is_file():
            return None
        try:
            return Outcome.from_json(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("dropping unreadable outbox file %s", path.name)
            path.unlink(missing_ok=True)
            return None

    def pending(self) -> list[Outcome]:
        if not self.dir.is_dir():
            return []
        found = []
        for path in sorted(self.dir.glob("*.json")):
            try:
                found.append(Outcome.from_json(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError, KeyError, TypeError):
                log.warning("dropping unreadable outbox file %s", path.name)
                path.unlink(missing_ok=True)
        return found

    def holds(self, submission_id: int, phase: str) -> bool:
        return self._file_for(submission_id, phase).is_file()

    def drop_stale_for_job(self, job: Job) -> bool:
        """If a held outcome was produced under older challenge pins or eval_config, discard it."""
        held = self.get(job.submission_id, job.phase)
        if held is None:
            return False
        att = _outcome_attestation(held)
        if not att:
            return False
        expected = environment_attestation(job)
        for key in ENV_ATTESTATION_KEYS:
            if key in att and key in expected and att[key].lower() != expected[key].lower():
                log.info(
                    "dropping stale outbox outcome for submission %s (%s): %s changed",
                    job.submission_id,
                    job.phase,
                    key,
                )
                self.remove(held)
                return True
        return False
