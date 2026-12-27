"""Unit tests for the PVCEvictor monitoring loop."""

import queue
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import evictor as evictor_module  # noqa: E402
from config import Config  # noqa: E402


class FakeProcess:
    """Stand-in for multiprocessing.Process that never forks."""

    instances: list["FakeProcess"] = []

    def __init__(self, target=None, args=(), name=None):
        self.target = target
        self.args = args
        self.name = name
        self.exitcode = None
        # The first activator dies right away, as if it was OOM-killed.
        first_activator = name.startswith("Activator") and not any(
            p.name.startswith("Activator") for p in FakeProcess.instances
        )
        self.alive = not first_activator
        FakeProcess.instances.append(self)

    def start(self):
        pass

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        pass

    def terminate(self):
        self.alive = False

    def kill(self):
        self.alive = False


class BusyResultQueue:
    """Result queue that always has a message, like during active deletion."""

    def __init__(self, evictor, max_messages):
        self.evictor = evictor
        self.remaining = max_messages

    def get(self, timeout=None):
        self.remaining -= 1
        if self.remaining <= 0:
            self.evictor.running = False
        return ("progress", 100, 1024)


def test_dead_activator_restarted_while_results_keep_arriving(tmp_path, monkeypatch):
    """A steady stream of results must not starve the child process health check."""
    monkeypatch.setenv("PVC_MOUNT_PATH", str(tmp_path))
    monkeypatch.setenv("NUM_CRAWLER_PROCESSES", "1")
    monkeypatch.setenv("ENABLE_DIR_CLEANUP", "false")
    monkeypatch.setattr(evictor_module.signal, "signal", lambda *_: None)
    evictor = evictor_module.PVCEvictor(Config.from_env())

    FakeProcess.instances = []
    monkeypatch.setattr(evictor_module.multiprocessing, "Process", FakeProcess)
    monkeypatch.setattr(evictor_module.time, "sleep", lambda _: None)
    monkeypatch.setattr(evictor_module, "PROCESS_HEALTH_CHECK_INTERVAL_SECONDS", 0.0, raising=False)
    evictor.result_queue = BusyResultQueue(evictor, max_messages=5)

    evictor.run()

    activators = [p for p in FakeProcess.instances if p.name.startswith("Activator")]
    assert len(activators) == 2, "dead activator was not restarted"


class ShutdownResultQueue:
    """SIGTERM arrives during get(), and every child has exited before it returns."""

    def __init__(self, evictor):
        self.evictor = evictor

    def get(self, timeout=None):
        self.evictor.running = False
        for process in FakeProcess.instances:
            process.alive = False
        raise queue.Empty


def test_children_that_exit_for_shutdown_are_not_restarted(tmp_path, monkeypatch):
    monkeypatch.setenv("PVC_MOUNT_PATH", str(tmp_path))
    monkeypatch.setenv("NUM_CRAWLER_PROCESSES", "2")
    monkeypatch.setenv("ENABLE_DIR_CLEANUP", "true")
    monkeypatch.setattr(evictor_module.signal, "signal", lambda *_: None)
    evictor = evictor_module.PVCEvictor(Config.from_env())

    FakeProcess.instances = []
    monkeypatch.setattr(evictor_module.multiprocessing, "Process", FakeProcess)
    monkeypatch.setattr(evictor_module.time, "sleep", lambda _: None)
    monkeypatch.setattr(evictor_module, "PROCESS_HEALTH_CHECK_INTERVAL_SECONDS", 0.0)
    evictor.result_queue = ShutdownResultQueue(evictor)

    evictor.run()

    started = [p.name for p in FakeProcess.instances]
    assert len(started) == 5, f"restarted during shutdown: {started}"


class StallingResultQueue:
    """By the first result, the deleter's current unlink has run for ten minutes."""

    def __init__(self, evictor, max_messages):
        self.evictor = evictor
        self.remaining = max_messages
        self.stalled = False

    def get(self, timeout=None):
        if not self.stalled:
            self.stalled = True
            self.evictor.deleter_watch.begin("/kv/stuck.bin")
            self.evictor.deleter_watch._started.value -= 600
        self.remaining -= 1
        if self.remaining <= 0:
            self.evictor.running = False
        return ("progress", 100, 1024)


def test_stalled_deleter_is_replaced_once(tmp_path, monkeypatch):
    monkeypatch.setenv("PVC_MOUNT_PATH", str(tmp_path))
    monkeypatch.setenv("NUM_CRAWLER_PROCESSES", "1")
    monkeypatch.setenv("ENABLE_DIR_CLEANUP", "false")
    monkeypatch.setenv("DELETER_STALL_TIMEOUT_SECONDS", "300")
    monkeypatch.setattr(evictor_module.signal, "signal", lambda *_: None)
    evictor = evictor_module.PVCEvictor(Config.from_env())

    FakeProcess.instances = []
    monkeypatch.setattr(evictor_module.multiprocessing, "Process", FakeProcess)
    monkeypatch.setattr(evictor_module.time, "sleep", lambda _: None)
    monkeypatch.setattr(evictor_module, "PROCESS_HEALTH_CHECK_INTERVAL_SECONDS", 0.0)
    evictor.result_queue = StallingResultQueue(evictor, max_messages=5)

    evictor.run()

    deleters = [p for p in FakeProcess.instances if p.name.startswith("Deleter")]
    assert len(deleters) == 2, "stalled deleter was not replaced exactly once"
    assert deleters[1].args[-1] is evictor.deleter_watch


class LateExitResultQueue:
    """The first deleter outlives the wait after SIGKILL, and its replacement stalls too."""

    def __init__(self, evictor):
        self.evictor = evictor
        self.steps = 0

    def get(self, timeout=None):
        self.steps += 1
        if self.steps == 2:
            next(p for p in FakeProcess.instances if p.name.startswith("Deleter")).alive = False
        else:
            self.evictor.deleter_watch.begin("/kv/stuck.bin")
            self.evictor.deleter_watch._started.value -= 600
        if self.steps == 5:
            self.evictor.running = False
        raise queue.Empty


def test_deleter_that_exits_late_is_replaced_once(tmp_path, monkeypatch):
    monkeypatch.setenv("PVC_MOUNT_PATH", str(tmp_path))
    monkeypatch.setenv("NUM_CRAWLER_PROCESSES", "1")
    monkeypatch.setenv("ENABLE_DIR_CLEANUP", "false")
    monkeypatch.setattr(evictor_module.signal, "signal", lambda *_: None)
    evictor = evictor_module.PVCEvictor(Config.from_env())

    FakeProcess.instances = []
    monkeypatch.setattr(FakeProcess, "kill", lambda self: None)
    monkeypatch.setattr(evictor_module.multiprocessing, "Process", FakeProcess)
    monkeypatch.setattr(evictor_module, "PROCESS_HEALTH_CHECK_INTERVAL_SECONDS", 0.0)
    evictor.result_queue = LateExitResultQueue(evictor)

    evictor.run()

    deleters = [p for p in FakeProcess.instances if p.name.startswith("Deleter")]
    assert len(deleters) == 2
    assert evictor.deleter_guard.unhealthy


class StallingCrawlerResultQueue:
    """By the first result, the second crawler's current scandir has run for ten minutes, and so does the next one."""

    def __init__(self, evictor, max_messages):
        self.evictor = evictor
        self.remaining = max_messages

    def get(self, timeout=None):
        watch = self.evictor.crawler_watches[1]
        if not watch.stalled_for(1e12):
            watch.begin("/kv/stuck")
            watch._started.value -= 600
        self.remaining -= 1
        if self.remaining <= 0:
            self.evictor.running = False
        raise queue.Empty


def test_stalled_crawler_is_replaced_once(tmp_path, monkeypatch):
    monkeypatch.setenv("PVC_MOUNT_PATH", str(tmp_path))
    monkeypatch.setenv("NUM_CRAWLER_PROCESSES", "2")
    monkeypatch.setenv("ENABLE_DIR_CLEANUP", "false")
    monkeypatch.setenv("CRAWLER_STALL_TIMEOUT_SECONDS", "300")
    monkeypatch.setattr(evictor_module.signal, "signal", lambda *_: None)
    evictor = evictor_module.PVCEvictor(Config.from_env())

    FakeProcess.instances = []
    monkeypatch.setattr(evictor_module.multiprocessing, "Process", FakeProcess)
    monkeypatch.setattr(evictor_module, "PROCESS_HEALTH_CHECK_INTERVAL_SECONDS", 0.0)
    evictor.result_queue = StallingCrawlerResultQueue(evictor, max_messages=5)

    evictor.run()

    started = [p.name for p in FakeProcess.instances if p.name.startswith("Crawler")]
    assert started == ["Crawler-P1", "Crawler-P2", "Crawler-P2"]
    assert [guard.unhealthy for guard in evictor.crawler_guards] == [False, True]
    replacement = FakeProcess.instances[-1]
    assert replacement.args[-1] is evictor.crawler_watches[1]
    assert replacement.args[5]._slot == 1


class CrawlerDiesInCallResultQueue:
    """By the first result, the crawler was killed during a scandir that had run for ten minutes."""

    def __init__(self, evictor, max_messages):
        self.evictor = evictor
        self.remaining = max_messages
        self.died = False

    def get(self, timeout=None):
        if not self.died:
            self.died = True
            self.evictor.crawler_watches[0].begin("/kv/slow")
            self.evictor.crawler_watches[0]._started.value -= 600
            next(p for p in FakeProcess.instances if p.name.startswith("Crawler")).alive = False
        self.remaining -= 1
        if self.remaining <= 0:
            self.evictor.running = False
        raise queue.Empty


def test_replacement_of_a_dead_crawler_is_not_taken_for_stalled(tmp_path, monkeypatch):
    monkeypatch.setenv("PVC_MOUNT_PATH", str(tmp_path))
    monkeypatch.setenv("NUM_CRAWLER_PROCESSES", "1")
    monkeypatch.setenv("ENABLE_DIR_CLEANUP", "false")
    monkeypatch.setattr(evictor_module.signal, "signal", lambda *_: None)
    evictor = evictor_module.PVCEvictor(Config.from_env())

    FakeProcess.instances = []
    monkeypatch.setattr(evictor_module.multiprocessing, "Process", FakeProcess)
    monkeypatch.setattr(evictor_module, "PROCESS_HEALTH_CHECK_INTERVAL_SECONDS", 0.0)
    evictor.result_queue = CrawlerDiesInCallResultQueue(evictor, max_messages=5)

    evictor.run()

    assert len([p for p in FakeProcess.instances if p.name.startswith("Crawler")]) == 2
    assert not evictor.crawler_guards[0].unhealthy
