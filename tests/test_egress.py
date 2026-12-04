# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The sandbox's egress proxy: the platform's allowlist, the private network, the proxy, and failing closed."""

import dataclasses
import hashlib
import json
from pathlib import Path

import httpx
import pytest
from helpers import FakeClock, FakeDocker, FakeSigner, make_config, mount_source
from test_evaluator import Rig
from test_runtime import Env, pairs, sandbox

from unidroid_subnet.clients.api import Api, ApiError
from unidroid_subnet.config import ConfigError, load_config, parse_config
from unidroid_subnet.engine import egress as eg
from unidroid_subnet.engine.egress import (
    Egress,
    acl_text,
    clean_entries,
    denied_targets,
    proxy_env,
    refused_hosts,
    target_host,
)
from unidroid_subnet.engine.runtime import DockerError, PathMap, Result
from unidroid_subnet.errors import Deferred, Failed, PinError

PROXY_IMAGE = "ghcr.io/unidroid-ai/egress-proxy@sha256:" + "f" * 64
ASSETS = "omniverse-content-production.s3-us-west-2.amazonaws.com"


def digest_of(hosts):
    return hashlib.sha256("\n".join(sorted(hosts)).encode()).hexdigest()


@pytest.fixture(autouse=True)
def _sockets_are_files(monkeypatch):
    from unidroid_subnet.engine.runtime import BrainRuntime

    monkeypatch.setattr(BrainRuntime, "_is_socket", staticmethod(lambda path: Path(path).is_file()))


# ------------------------------------------------------------------ the list

def test_entries_are_cleaned_sorted_and_unique():
    ok, refused = clean_entries([" B.example.com ", "a.example.com", "a.example.com", "*.cdn.example.com"])
    assert ok == ["*.cdn.example.com", "a.example.com", "b.example.com"] and refused == []


@pytest.mark.parametrize("entry", [
    "", "localhost", "example", "1.2.3.4", "10.0.0.1", "*.1.2.3.4", "https://a.example.com", "a.example.com:443",
    "a.example.com/path", "user@a.example.com", "a b.example.com", "a..example.com", "-a.example.com",
    "cloudfront.net", "*.cloudfront.net", "*.amazonaws.com", "amazonaws.com", "x.github.io".replace("x.", "*."),
    "a" * 64 + ".example.com", 5, None, "*.", "*",
])
def test_an_unsafe_entry_is_refused_even_if_the_platform_sent_it(entry):
    ok, refused = clean_entries([entry, "good.example.com"])
    assert ok == ["good.example.com"] and len(refused) == 1


def test_a_specific_bucket_host_is_allowed():
    assert clean_entries([ASSETS]) == ([ASSETS], [])


def test_the_acl_file_has_exact_hosts_and_dotted_wildcards_and_no_overlap():
    text = acl_text(["*.example.com", "a.example.com", "exact.org", "*.deep.example.com"])
    # Squid ignores an entry that a ".host" entry covers (with a warning); those add no access, so they are not written.
    assert text.splitlines() == [".example.com", "exact.org"]
    assert text.endswith("\n")


def test_the_acl_file_keeps_a_host_that_no_wildcard_covers():
    assert acl_text(["a.example.com", "*.other.org"]).splitlines() == ["a.example.com", ".other.org"]


def test_denied_targets_come_from_the_proxy_log():
    log = (
        "[02/Dec/2026:10:00:00 +0000] 172.18.0.3 TCP_TUNNEL/200 CONNECT good.example.com:443\n"
        "[02/Dec/2026:10:00:01 +0000] 172.18.0.3 TCP_DENIED/403 CONNECT bad.example.com:443\n"
        "[02/Dec/2026:10:00:02 +0000] 172.18.0.3 TCP_DENIED/403 CONNECT bad.example.com:443\n"
        "[02/Dec/2026:10:00:03 +0000] 172.18.0.3 NONE_NONE/400 GET http://x.example/\n"
        "[02/Dec/2026:10:00:04 +0000] 172.18.0.3 TCP_DENIED/403 GET http://plain.example.com/a\n"
    )
    assert denied_targets(log) == ["bad.example.com:443", "plain.example.com"]
    assert denied_targets("") == []


def test_refused_hosts_are_what_an_admin_could_fix_by_listing_them():
    log = (
        "[t] 172.18.0.3 TCP_TUNNEL/200 CONNECT good.example.com:443\n"
        "[t] 172.18.0.3 TCP_DENIED/403 CONNECT Telemetry.Example.com:443\n"
        "[t] 172.18.0.3 TCP_DENIED/403 CONNECT telemetry.example.com:443\n"
        "[t] 172.18.0.3 TCP_DENIED/403 GET http://dcb18d6mfegct.cloudfront.net/a/b?c=1\n"
        "[t] 172.18.0.3 TCP_DENIED/403 HEAD http://dcb18d6mfegct.cloudfront.net:80/a\n"
        "[t] 172.18.0.3 TCP_DENIED/403 CONNECT other.example.com:8443\n"  # another port: listing would not help
        "[t] 172.18.0.3 TCP_DENIED/403 GET http://other.example.com:8080/\n"
        "[t] 172.18.0.3 TCP_DENIED/403 CONNECT 169.254.169.254:443\n"  # an IP literal is never listable
        "[t] 172.18.0.3 TCP_DENIED/403 CONNECT [::1]:443\n"
        "[t] 172.18.0.3 TCP_DENIED/403 GET /\n"
        "[t] 172.18.0.3 NONE_NONE/400 GET http://x.example/\n"
    )
    assert refused_hosts(log) == [("dcb18d6mfegct.cloudfront.net", "http"), ("telemetry.example.com", "https")]
    assert refused_hosts("") == []


def test_a_denied_target_names_its_host_with_or_without_a_port():
    assert target_host("a.example.com:443") == "a.example.com"
    assert target_host("A.Example.com") == "a.example.com"
    assert target_host("[::1]:443") == "::1"
    assert target_host("") is None


# ------------------------------------------------------------------ the sandbox command

def test_the_sandbox_defaults_to_no_network_and_no_proxy_variables(tmp_path):
    cmd = sandbox(make_config(tmp_path / "work"))
    assert ("--network", "none") in pairs(cmd)
    assert not any("proxy" in a.lower() for a in cmd)


def test_an_egress_session_puts_the_sandbox_on_its_private_network_with_the_proxy_variables(tmp_path):
    cfg = make_config(tmp_path / "work")
    cmd = sandbox(cfg, network="unidroid-egressnet-x", env=proxy_env())
    assert ("--network", "unidroid-egressnet-x") in pairs(cmd) and ("--network", "none") not in pairs(cmd)
    assert ("-e", "HTTPS_PROXY=http://egress-proxy:3128") in pairs(cmd)
    assert ("-e", "https_proxy=http://egress-proxy:3128") in pairs(cmd)
    for flag in ("--privileged", "--cap-add"):
        assert cmd.count(flag) == (1 if flag == "--cap-add" else 0)
    assert ("--network", "host") not in pairs(cmd)


def test_the_proxy_command_is_locked_down_and_only_sees_the_list_read_only(tmp_path):
    cfg = make_config(tmp_path / "work")
    cmd = eg.proxy_command(cfg, "unidroid-egress-x", image=PROXY_IMAGE, allowlist_dir="/h/egress")
    assert cmd[-1] == PROXY_IMAGE
    assert ("--cap-drop", "ALL") in pairs(cmd) and "--read-only" in cmd and ("--network", "bridge") in pairs(cmd)
    assert ("--security-opt", "no-new-privileges") in pairs(cmd)
    assert "/h/egress:/etc/egress:ro" in cmd
    assert all(flag not in cmd for flag in ("--privileged", "--cap-add", "--gpus", "--pid", "--device"))
    assert "docker.sock" not in " ".join(cmd) and "--env-file" not in cmd


def test_the_private_network_is_internal():
    cmd = eg.network_command("unidroid-egressnet-x")
    assert "--internal" in cmd and cmd[:2] == ["network", "create"]


# ------------------------------------------------------------------ starting and stopping

class Rigged:
    def __init__(self, tmp_path):
        self.cfg = make_config(tmp_path / "work")
        self.docker = FakeDocker()
        self.clock = FakeClock()
        self.egress = Egress(self.docker, self.cfg, lambda p: f"/host{p.as_posix()}", sleep=self.clock.sleep,
                             clock=self.clock)
        self.job = tmp_path / "job"
        self.job.mkdir()
        self.notes: list[str] = []

    def start(self, entries=("a.example.com", "*.b.org")):
        return self.egress.start("7-abc", self.job, list(entries), PROXY_IMAGE, self.notes.append)


@pytest.fixture
def rigged(tmp_path):
    return Rigged(tmp_path)


def test_start_writes_the_list_creates_the_network_and_waits_for_a_healthy_proxy(rigged):
    session = rigged.start()
    assert session.network == "unidroid-egressnet-7-abc" and session.proxy == "unidroid-egress-7-abc"
    assert session.env["HTTPS_PROXY"] == "http://egress-proxy:3128"
    assert (rigged.job / "egress" / "allowed.txt").read_text() == "a.example.com\n.b.org\n"
    calls = rigged.docker.calls
    kinds = [c[:2] if c[0] == "network" else c[:1] for c in calls]
    assert kinds == [["network", "create"], ["run"], ["network", "connect"], ["inspect"]]
    run = next(c for c in calls if c[0] == "run")
    assert f"/host{(rigged.job / 'egress').as_posix()}:/etc/egress:ro" in run
    connect = next(c for c in calls if c[:2] == ["network", "connect"])
    assert connect == ["network", "connect", "--alias", "egress-proxy", session.network, session.proxy]
    assert any("allows 2 host(s): a.example.com, *.b.org" in n for n in rigged.notes)


def test_stop_removes_the_proxy_and_the_network(rigged):
    session = rigged.start()
    rigged.egress.stop(session)
    assert rigged.docker.removed == [session.proxy] and rigged.docker.removed_networks == [session.network]


def test_stop_never_raises(rigged):
    session = rigged.start()

    def boom(*_a, **_k):
        raise DockerError("gone")

    rigged.docker.remove = boom
    rigged.docker.run = boom
    rigged.egress.stop(session)


@pytest.mark.parametrize("attribute, fragment", [
    ("network_create", "create the sandbox network"),
    ("proxy_start", "start the egress proxy"),
    ("network_connect", "connect the egress proxy"),
])
def test_a_step_that_fails_is_deferred_and_leaves_nothing_behind(rigged, attribute, fragment):
    setattr(rigged.docker, attribute, Result(1, "", "no space left"))
    with pytest.raises(Deferred, match=fragment):
        rigged.start()
    assert rigged.docker.removed_networks == ["unidroid-egressnet-7-abc"]


def test_a_proxy_that_exits_is_deferred_with_its_log(rigged):
    rigged.docker.proxy_inspect = Result(0, "exited unhealthy", "")
    rigged.docker.proxy_log = "FATAL: bad squid.conf"
    with pytest.raises(Deferred, match="stopped before it was ready.*bad squid.conf"):
        rigged.start()


def test_a_proxy_that_never_gets_healthy_is_deferred_after_the_timeout(rigged):
    rigged.docker.proxy_inspect = Result(0, "running starting", "")
    with pytest.raises(Deferred, match="not healthy after 60 s"):
        rigged.start()
    assert rigged.clock.now >= eg.READY_TIMEOUT_S
    assert rigged.docker.removed_networks, "the half-started network is cleaned up"


def test_a_proxy_whose_healthcheck_gave_up_is_deferred_at_once_with_its_log(rigged):
    rigged.docker.proxy_inspect = Result(0, "running unhealthy", "")
    rigged.docker.proxy_log = "FATAL: something"
    with pytest.raises(Deferred, match="unhealthy: FATAL: something"):
        rigged.start()
    assert rigged.clock.now == 0, "no waiting for the deadline"


def test_an_image_without_a_healthcheck_is_never_treated_as_ready(rigged):
    rigged.docker.proxy_inspect = Result(0, "running", "")
    with pytest.raises(Deferred, match="not healthy"):
        rigged.start()


def test_a_proxy_that_vanished_is_deferred(rigged):
    rigged.docker.proxy_inspect = Result(1, "", "No such object")
    with pytest.raises(Deferred, match="stopped before it was ready"):
        rigged.start()


# ------------------------------------------------------------------ the evaluation

@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def with_egress(env, *hosts):
    return dataclasses.replace(env.inputs, egress=tuple(hosts or ("a.example.com",)), egress_image=PROXY_IMAGE)


def sandbox_run(env):
    return next(c for c in env.docker.calls if "--name" in c and c[c.index("--name") + 1] == "unidroid-sandbox-7-abc")


def test_no_listed_host_means_no_proxy_and_no_network(env):
    env.rt.evaluate(env.inputs)
    assert ("--network", "none") in pairs(sandbox_run(env))
    assert not env.commands("create") and not [c for c in env.docker.calls if c[:1] == ["inspect"]]
    assert env.docker.removed_networks == []


def test_a_listed_host_runs_the_sandbox_on_the_private_network_and_tears_down_after(env):
    result = env.rt.evaluate(with_egress(env))
    assert json.loads(result.read_text())["score"] == 0.5
    run = sandbox_run(env)
    assert ("--network", "unidroid-egressnet-7-abc") in pairs(run) and ("--network", "none") not in pairs(run)
    assert ("-e", "HTTPS_PROXY=http://egress-proxy:3128") in pairs(run)
    assert set(env.docker.removed) == {"unidroid-brain-7-abc", "unidroid-sandbox-7-abc", "unidroid-egress-7-abc"}
    assert env.docker.removed_networks == ["unidroid-egressnet-7-abc"]


def test_the_proxy_starts_only_after_the_brain_is_up_and_before_the_sandbox(env):
    env.rt.evaluate(with_egress(env))
    order = []
    for call in env.docker.calls:
        if call[:2] == ["network", "create"]:
            order.append("net")
        elif "--name" in call:
            order.append(call[call.index("--name") + 1].split("-")[1])
    assert order.index("brain") < order.index("net") < order.index("egress") < order.index("sandbox")


def test_the_proxy_is_removed_when_the_sandbox_fails_unexpectedly(env):
    env.docker.sandbox = RuntimeError("bug")
    with pytest.raises(RuntimeError):
        env.rt.evaluate(with_egress(env))
    assert "unidroid-egress-7-abc" in env.docker.removed and env.docker.removed_networks


def test_a_proxy_that_cannot_start_defers_and_never_runs_the_sandbox(env):
    env.docker.proxy_start = Result(1, "", "boom")
    with pytest.raises(Deferred, match="start the egress proxy"):
        env.rt.evaluate(with_egress(env))
    assert not [c for c in env.docker.calls if "--name" in c and "unidroid-sandbox-7-abc" in c]
    assert set(env.docker.removed) >= {"unidroid-brain-7-abc"}


def test_an_operator_network_wins_and_no_proxy_is_started(tmp_path):
    env = Env(tmp_path, sandbox={"network": "unidroid-restricted"})
    env.rt.evaluate(with_egress(env))
    assert ("--network", "unidroid-restricted") in pairs(sandbox_run(env))
    assert not [c for c in env.docker.calls if c[:2] == ["network", "create"]]


def test_no_proxy_image_means_no_proxy_even_with_a_list(tmp_path):
    env = Env(tmp_path)
    env.rt.evaluate(dataclasses.replace(with_egress(env), egress_image=""))
    assert ("--network", "none") in pairs(sandbox_run(env))
    assert not [c for c in env.docker.calls if c[:2] == ["network", "create"]]


def failing_sandbox(env, *, exit_code=2):
    def run(args):
        (mount_source(args, "/out") / "sandbox_status.json").write_text(json.dumps({"stage": "eval", "exit_code": exit_code}))
        return Result(exit_code, "", "")

    env.docker.sandbox = run


DENIED = "[02/Dec/2026:10:00:01 +0000] 172.18.0.3 TCP_DENIED/403 CONNECT missing.example.com:443\n"


def test_a_failure_after_the_proxy_refused_a_host_is_deferred_not_the_miners(env):
    failing_sandbox(env)
    env.docker.proxy_log = DENIED
    with pytest.raises(Deferred, match=r"refused missing\.example\.com:443") as exc:
        env.rt.evaluate(with_egress(env))
    assert exc.value.retry_after_s == 900


def test_a_failure_with_no_refusal_stays_the_evaluations_failure(env):
    failing_sandbox(env)
    env.docker.proxy_log = "[t] 172.18.0.3 TCP_TUNNEL/200 CONNECT a.example.com:443\n"
    with pytest.raises(Failed, match="evaluation_failed"):
        env.rt.evaluate(with_egress(env))


def test_a_refusal_never_turns_a_scored_result_into_a_deferral(env):
    env.docker.proxy_log = DENIED
    assert json.loads(env.rt.evaluate(with_egress(env)).read_text())["score"] == 0.5


def test_a_dead_brain_stays_the_miners_failure_even_if_the_proxy_refused_something(env):
    def run(args):
        env.docker.brain_state = {"status": "exited", "exit_code": 139, "oom": False}
        return Result(1, "", "")

    env.docker.sandbox = run
    env.docker.proxy_log = DENIED
    with pytest.raises(Failed, match="exited with code 139"):
        env.rt.evaluate(with_egress(env))


def test_the_proxy_log_is_recorded_in_the_job_log(env):
    class Log:
        def __init__(self):
            self.notes, self.sections = [], []

        def note(self, text):
            self.notes.append(text)

        def section(self, title, text, **_):
            self.sections.append((title, text))

    log = Log()
    env.docker.proxy_log = DENIED
    env.rt.evaluate(dataclasses.replace(with_egress(env), log=log))
    assert ("egress proxy log", DENIED) in log.sections
    assert any("the egress proxy refused: missing.example.com:443" in n for n in log.notes)


def test_refused_hosts_are_reported_to_the_platform(env):
    failing_sandbox(env)
    env.docker.proxy_log = DENIED + "[t] 172.18.0.3 TCP_DENIED/403 GET http://cdn.example.com/x\n"
    reported = []
    inputs = dataclasses.replace(with_egress(env), report_refused=reported.append)
    with pytest.raises(Deferred, match=r"Requested hosts"):
        env.rt.evaluate(inputs)
    assert reported == [[("cdn.example.com", "http"), ("missing.example.com", "https")]]


def test_nothing_is_reported_when_nothing_was_refused(env):
    env.docker.proxy_log = "[t] 172.18.0.3 TCP_TUNNEL/200 CONNECT a.example.com:443\n"
    reported = []
    env.rt.evaluate(dataclasses.replace(with_egress(env), report_refused=reported.append))
    assert reported == []


def test_a_report_that_fails_does_not_change_the_outcome(env):
    def boom(_):
        raise ApiError(503, "unavailable")

    env.docker.proxy_log = DENIED
    assert env.rt.evaluate(dataclasses.replace(with_egress(env), report_refused=boom)).is_file()


def test_a_report_that_fails_still_defers_a_job_the_proxy_broke(env):
    def boom(_):
        raise ApiError(503, "unavailable")

    failing_sandbox(env)
    env.docker.proxy_log = DENIED
    with pytest.raises(Deferred, match="missing.example.com"):  # not turned into an error or a failure
        env.rt.evaluate(dataclasses.replace(with_egress(env), report_refused=boom))


def test_an_ignored_host_is_still_refused_but_never_defers_the_job(env):
    failing_sandbox(env)
    env.docker.proxy_log = DENIED
    inputs = dataclasses.replace(with_egress(env), egress_ignored=("missing.example.com",))
    with pytest.raises(Failed, match="evaluation_failed"):
        env.rt.evaluate(inputs)


def test_only_the_non_ignored_hosts_are_named_when_a_job_is_deferred(env):
    failing_sandbox(env)
    env.docker.proxy_log = DENIED + "[t] 172.18.0.3 TCP_DENIED/403 CONNECT needed.example.com:443\n"
    inputs = dataclasses.replace(with_egress(env), egress_ignored=("missing.example.com",))
    with pytest.raises(Deferred) as exc:
        env.rt.evaluate(inputs)
    assert "needed.example.com:443" in str(exc.value) and "missing.example.com" not in str(exc.value)


def test_a_log_that_cannot_be_read_does_not_hide_the_result(env, monkeypatch):
    monkeypatch.setattr(env.rt.egress, "logs", lambda session: (_ for _ in ()).throw(DockerError("gone")))
    assert env.rt.evaluate(with_egress(env)).is_file()


# ------------------------------------------------------------------ the image

def test_the_proxy_image_must_be_pinned_by_digest(env):
    with pytest.raises(PinError):
        env.rt.ensure_egress_image("ghcr.io/unidroid-ai/egress-proxy:latest")
    with pytest.raises(PinError):
        env.rt.ensure_egress_image("ghcr.io/evil/egress-proxy@sha256:" + "f" * 64)


def test_the_proxy_image_is_pulled_only_when_absent_and_must_carry_the_digest(env):
    env.docker.present = False
    env.rt.ensure_egress_image(PROXY_IMAGE)
    assert ["pull", PROXY_IMAGE] in env.docker.calls
    env.docker.calls.clear()
    env.rt.ensure_egress_image(PROXY_IMAGE)
    assert not [c for c in env.docker.calls if c[:1] == ["pull"]]
    env.docker.digests = ["ghcr.io/unidroid-ai/egress-proxy@sha256:" + "0" * 64]
    with pytest.raises(Deferred, match="pinned digest"):
        env.rt.ensure_egress_image(PROXY_IMAGE)


def test_a_failed_pull_of_the_proxy_image_is_deferred(env):
    env.docker.present = False
    env.docker.pull_error = DockerError("registry down")
    with pytest.raises(Deferred, match="registry down"):
        env.rt.ensure_egress_image(PROXY_IMAGE)


# ------------------------------------------------------------------ the job runner: the list, fail closed

def rig_with_proxy(tmp_path, monkeypatch, **sandbox_settings):
    return Rig(tmp_path, monkeypatch, sandbox=sandbox_settings)


def listed(rig, *hosts, digest=None):
    """The platform's list, naming the proxy image to run (``proxy_image``)."""
    rig.api.egress_response = {"hosts": list(hosts), "digest": digest or digest_of(hosts), "port": 443,
                               "proxy_image": PROXY_IMAGE}


def sandbox_network(rig):
    run = next(c for c in rig.docker.calls if "--name" in c and c[c.index("--name") + 1].startswith("unidroid-sandbox-"))
    return dict(pairs(run))["--network"]


def test_a_platform_that_names_no_proxy_image_keeps_the_sandbox_offline(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    rig.api.egress_response = {"hosts": ["a.example.com"], "digest": "", "port": 443}
    assert rig.runner.run(rig.job()).status == "scored"
    assert rig.api.egress_calls == 1 and sandbox_network(rig) == "none"
    assert not [c for c in rig.docker.calls if c[:2] == ["network", "create"]]


def test_the_proxy_image_the_platform_names_is_the_one_that_runs(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    listed(rig, ASSETS, "a.example.com")
    assert rig.runner.run(rig.job()).status == "scored"
    assert sandbox_network(rig).startswith("unidroid-egressnet-")
    proxy_run = next(c for c in rig.docker.calls if c[:1] == ["run"] and "--name" in c
                     and c[c.index("--name") + 1].startswith("unidroid-egress-"))
    assert proxy_run[-1] == PROXY_IMAGE


def test_a_proxy_image_the_platform_names_that_is_not_pinned_defers_the_job(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    listed(rig, "a.example.com")
    rig.api.egress_response["proxy_image"] = "ghcr.io/evil/egress-proxy@sha256:" + "f" * 64
    with pytest.raises(Deferred, match="not pinned by digest"):
        rig.runner.run(rig.job())
    assert rig.hf.calls == [] and not [c for c in rig.docker.calls if c[:2] == ["network", "create"]]


def test_a_listed_host_gives_the_sandbox_only_the_proxy(tmp_path, monkeypatch):
    rig = rig_with_proxy(tmp_path, monkeypatch)
    listed(rig, ASSETS, "a.example.com")
    outcome = rig.runner.run(rig.job())
    assert outcome.status == "scored" and rig.api.egress_calls == 1
    assert sandbox_network(rig).startswith("unidroid-egressnet-")
    assert [c for c in rig.docker.calls if c[:2] == ["network", "create"]]
    assert rig.docker.removed_networks and rig.leftovers() == []


def test_an_empty_list_keeps_the_sandbox_offline(tmp_path, monkeypatch):
    rig = rig_with_proxy(tmp_path, monkeypatch)
    listed(rig)
    assert rig.runner.run(rig.job()).status == "scored"
    assert sandbox_network(rig) == "none" and not [c for c in rig.docker.calls if c[:2] == ["network", "create"]]


def test_a_list_that_cannot_be_read_defers_the_job_and_never_opens_a_network(tmp_path, monkeypatch):
    rig = rig_with_proxy(tmp_path, monkeypatch)
    rig.api.egress_error = ApiError(503, "unavailable")
    with pytest.raises(Deferred, match="cannot read the sandbox egress list") as exc:
        rig.runner.run(rig.job())
    assert exc.value.retry_after_s == 300
    assert rig.hf.calls == [] and not [c for c in rig.docker.calls if c[:1] == ["run"]]


def test_a_list_whose_digest_does_not_match_is_not_used(tmp_path, monkeypatch):
    rig = rig_with_proxy(tmp_path, monkeypatch)
    listed(rig, "a.example.com", digest="0" * 64)
    with pytest.raises(Deferred, match="does not match its digest"):
        rig.runner.run(rig.job())
    assert rig.hf.calls == []


def test_a_list_without_a_digest_is_still_cleaned(tmp_path, monkeypatch):
    rig = rig_with_proxy(tmp_path, monkeypatch)
    rig.api.egress_response = {"hosts": ["a.example.com"], "port": 443, "proxy_image": PROXY_IMAGE}
    assert rig.runner.run(rig.job()).status == "scored"


def test_unsafe_entries_are_dropped_and_if_none_is_left_there_is_no_network(tmp_path, monkeypatch):
    rig = rig_with_proxy(tmp_path, monkeypatch)
    listed(rig, "cloudfront.net", "10.0.0.1", "*.amazonaws.com")
    assert rig.runner.run(rig.job()).status == "scored"
    assert sandbox_network(rig) == "none"


def test_an_operator_network_means_the_list_is_not_even_fetched(tmp_path, monkeypatch):
    rig = rig_with_proxy(tmp_path, monkeypatch, network="unidroid-restricted")
    listed(rig, "a.example.com")
    assert rig.runner.run(rig.job()).status == "scored"
    assert rig.api.egress_calls == 0 and sandbox_network(rig) == "unidroid-restricted"


def test_the_platforms_ignored_hosts_and_the_reporter_reach_the_runtime(tmp_path, monkeypatch):
    rig = rig_with_proxy(tmp_path, monkeypatch)
    listed(rig, "a.example.com")
    rig.api.egress_response["ignored"] = [" Telemetry.Example.com ", 5, ""]
    rig.docker.proxy_log = "[t] 172.18.0.3 TCP_DENIED/403 CONNECT telemetry.example.com:443\n"
    assert rig.runner.run(rig.job()).status == "scored"
    assert [r for r, _ in rig.api.refused_reports] == [[("telemetry.example.com", "https")]]
    assert rig.api.refused_reports[0][1]  # the job id travels with the report


def test_a_platform_without_an_ignored_list_still_works(tmp_path, monkeypatch):
    rig = rig_with_proxy(tmp_path, monkeypatch)
    listed(rig, "a.example.com")
    assert "ignored" not in rig.api.egress_response
    assert rig.runner.run(rig.job()).status == "scored"
    assert rig.api.refused_reports == []


def test_a_proxy_image_that_does_not_carry_its_digest_defers_the_job(tmp_path, monkeypatch):
    rig = rig_with_proxy(tmp_path, monkeypatch)
    listed(rig, "a.example.com")
    rig.docker.digests = ["ghcr.io/unidroid-ai/egress-proxy@sha256:" + "0" * 64]
    with pytest.raises(Deferred, match="pinned digest"):
        rig.runner.run(rig.job())
    assert rig.hf.calls == []


# ------------------------------------------------------------------ the client and the config

def make_api(handler):
    return Api("https://api.example/", FakeSigner(), transport=httpx.MockTransport(handler), api_key="the-key")


def test_the_egress_list_is_read_with_the_api_key_and_the_hotkey():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"hosts": ["a.example.com"], "digest": "d", "port": 443})

    api = make_api(handler)
    assert api.egress()["hosts"] == ["a.example.com"]
    request = seen[0]
    assert request.method == "GET" and request.url.path == "/v1/validator/egress"
    assert request.headers["Authorization"] == "Bearer the-key" and dict(request.url.params) == {"hotkey": FakeSigner.ss58}


def test_refused_hosts_are_posted_with_the_api_key_and_the_hotkey():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"recorded": 1, "skipped": 0})

    api = make_api(handler)
    assert api.report_refused([("a.example.com", "http")], job="1:public") == {"recorded": 1, "skipped": 0}
    request = seen[0]
    assert request.method == "POST" and request.url.path == "/v1/validator/egress/refused"
    assert request.headers["Authorization"] == "Bearer the-key" and dict(request.url.params) == {"hotkey": FakeSigner.ss58}
    assert json.loads(request.content) == {"refused": [{"host": "a.example.com", "kind": "http"}], "job": "1:public"}


def test_a_refused_report_that_the_platform_rejects_raises_api_error():
    api = make_api(lambda request: httpx.Response(404, json={"detail": "not found"}))
    with pytest.raises(ApiError):
        api.report_refused([("a.example.com", "https")])


@pytest.mark.parametrize("body", [{}, {"hosts": "a.example.com"}, [], "x"])
def test_an_egress_response_without_a_host_list_is_refused(body):
    api = make_api(lambda request: httpx.Response(200, json=body))
    with pytest.raises(ApiError):
        api.egress()


def minimal(**overrides):
    return {"chain": {"netuid": 131}, "runtime": {"work_dir": "/var/lib/unidroid"}, **overrides}


def test_the_uplink_comes_from_the_file_or_the_environment():
    assert parse_config(minimal()).sandbox.egress_uplink == "bridge"
    assert parse_config(minimal(sandbox={"egress_uplink": "uplink"})).sandbox.egress_uplink == "uplink"
    cfg = load_config({"UNIDROID_CHAIN_NETUID": "131", "UNIDROID_SANDBOX_EGRESS_UPLINK": "uplink2"})
    assert cfg.sandbox.egress_uplink == "uplink2"


def test_the_proxy_image_is_not_a_validator_setting():
    # The platform names it. An old .env that still sets it is ignored, not an error, and cannot change the image.
    cfg = load_config({"UNIDROID_CHAIN_NETUID": "131", "UNIDROID_SANDBOX_EGRESS_PROXY_IMAGE": PROXY_IMAGE})
    assert not hasattr(cfg.sandbox, "egress_proxy_image")
    with pytest.raises(ConfigError):
        parse_config(minimal(sandbox={"egress_proxy_image": PROXY_IMAGE}))


@pytest.mark.parametrize("uplink", ["host", "none", "container:abc"])
def test_an_uplink_that_is_not_a_real_network_is_refused(uplink):
    with pytest.raises(ConfigError, match="egress_uplink"):
        parse_config(minimal(sandbox={"egress_uplink": uplink}))


def test_the_workdir_path_map_is_used_for_the_allowlist_mount(tmp_path):
    work = tmp_path / "work"
    cfg = make_config(work)
    docker = FakeDocker()
    clock = FakeClock()
    egress = Egress(docker, cfg, PathMap(work, Path("/srv/host-work")).host, sleep=clock.sleep, clock=clock)
    job = work / "jobs" / "7-abc"
    job.mkdir(parents=True)
    egress.start("7-abc", job, ["a.example.com"], PROXY_IMAGE, lambda text: None)
    run = next(c for c in docker.calls if c[0] == "run")
    assert mount_source(run, "/etc/egress") == Path("/srv/host-work/jobs/7-abc/egress")
