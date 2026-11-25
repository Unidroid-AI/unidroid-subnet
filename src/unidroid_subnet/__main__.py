# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""``unidroid-validator``: run the validator, check its setup, or preview the weights it would set."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from pathlib import Path

from unidroid_subnet import __version__
from unidroid_subnet.clients.api import Api, ApiError
from unidroid_subnet.clients.chain import (
    BittensorChain,
    ChainError,
    HotkeySigner,
    TargetsError,
    WalletError,
    compute_weights,
    describe,
    parse_targets,
)
from unidroid_subnet.config import Config, ConfigError, load_config
from unidroid_subnet.engine.runtime import BrainRuntime, Docker, PathMap
from unidroid_subnet.engine.validator import JobRunner, Outbox, StartupError, Validator, work_dirs
from unidroid_subnet.storage.caches import RepoCache

DEFAULT_CONFIG = "config/validator.yaml"
CONFIG_ENV = "UNIDROID_VALIDATOR_CONFIG"


def setup_logging(level: str) -> None:
    logging.basicConfig(level=level.upper(), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        stream=sys.stdout)
    # httpx logs full request URLs at INFO, and a presigned download link is a credential.
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def build(cfg: Config) -> Validator:
    signer = HotkeySigner(cfg.wallet_name, cfg.wallet_hotkey, cfg.wallet_path)
    api_key = cfg.api_key
    if cfg.mode == "full" and not api_key:
        raise StartupError("no Unidroid API key: set api.key in the config. It is needed to "
                           "read the queue of submissions to evaluate")
    api = Api(cfg.api_url, signer, timeout=cfg.api_timeout_s, api_key=api_key)
    chain = BittensorChain(cfg.network, cfg.netuid, signer.wallet)
    work = work_dirs(cfg)
    outbox = Outbox(work / "outbox")
    if cfg.mode != "full":
        return Validator(cfg, api, signer, chain, None, None, outbox)
    docker = Docker()
    runtime = BrainRuntime(docker, cfg, PathMap(cfg.runtime.work_dir, cfg.runtime.host_work_dir))
    runner = JobRunner(cfg, api, runtime, RepoCache(cfg.cache_dir))
    return Validator(cfg, api, signer, chain, runner, docker, outbox)


def cmd_run(cfg: Config) -> int:
    validator = build(cfg)

    def _stop(signum, _frame):  # raise so `finally` blocks remove containers
        logging.getLogger(__name__).info("signal %s: shutting down", signum)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _stop)
    try:
        validator.run()
    except KeyboardInterrupt:
        pass
    return 0


def cmd_check(cfg: Config) -> int:
    validator = build(cfg)
    validator.startup()
    print(f"ok: mode {cfg.mode}, subnet {cfg.netuid} on {cfg.network}, hotkey {validator.signer.ss58}")
    return 0


def cmd_weights(cfg: Config, apply: bool) -> int:
    validator = build(cfg)
    assert validator.chain is not None
    try:
        targets = parse_targets(validator.api.weight_targets())
        vector = compute_weights(targets, validator.chain.hotkey_uids())
    except (ApiError, TargetsError, ChainError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(describe(vector))
    if apply:
        validator.chain.set_weights(vector)
        print("weights set")
    else:
        print("dry run: add --apply to set them")
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="unidroid-validator", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--config", default=os.environ.get(CONFIG_ENV, DEFAULT_CONFIG), type=Path)
    parser.add_argument("--log-level", default="info", choices=("debug", "info", "warning", "error"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="evaluate jobs and set weights")
    sub.add_parser("check", help="validate the config, the platform, Docker and git")
    preview = sub.add_parser("weights", help="show the weight vector from the live targets and metagraph")
    preview.add_argument("--apply", action="store_true", help="set the weights on chain instead of printing them")
    args = parser.parse_args(argv)
    setup_logging(args.log_level)
    try:
        cfg = load_config(args.config)
        if args.command == "run":
            code = cmd_run(cfg)
        elif args.command == "check":
            code = cmd_check(cfg)
        else:
            code = cmd_weights(cfg, args.apply)
    except (ConfigError, StartupError, WalletError, ChainError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
