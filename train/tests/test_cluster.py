"""One job on several machines (door/cluster.py): Python's standard library,
no GPU, three machines on this computer, each with a folder of its own.

    python3 -m unittest tests.test_cluster
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from door import cluster as C  # noqa: E402
from door import jobs as J  # noqa: E402
from door import launch  # noqa: E402
from door.jobs import JobError  # noqa: E402
from door.models import Models, net_bytes  # noqa: E402
from door.server import Door, serve  # noqa: E402
from test_door import OWNER, Downloader, fake_catalog, lingering  # noqa: E402

KEY = "ab" * 32
H200 = {"name": "NVIDIA H200", "memoryGb": 141}

# A trainer stand-in, started on every machine: it writes what it was told
# and found, then does what the job's name says of its machine.
STAND_IN = r'''
import hashlib, json, os, sys, time
job = json.load(open(sys.argv[1]))
rank = os.environ.get("NODE_RANK", "0")
folder = os.path.dirname(sys.argv[1])
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
seen = {"env": {k: os.environ.get(k) for k in ("NUM_NODES", "NODE_RANK", "GPUS_PER_NODE", "MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "FILES_DIR", "OUTPUT_DIR", "BASE_MODEL_DIR", "AGENTGATES_CLUSTER_KEY")},
        "pid": os.getpid(), "data": [sha(p) for p in job["data"]], "paths": job["data"] + [job["output"], job["progress"], job["base"]["path"]],
        "base": sorted(os.listdir(job["base"]["path"])), "gpus": job["gpus"], "machines": job["machines"], "parallel": job["parallel"]}
out = os.path.join(os.environ["CLUSTER_TEST_OUT"], f"{job['name']}-{rank}.json")
open(out + ".tmp", "w").write(json.dumps(seen)); os.replace(out + ".tmp", out)
does = dict(p.split("=") for p in (job["name"] or "").split("--")[1:]).get(rank, "")
print("machine", rank, "does", does or "its work", flush=True)
if does == "fails":
    open(os.path.join(folder, "stopped-5.txt"), "w").write("CUDA out of memory on this one")
    print("=" * 40, flush=True); sys.exit(3)
if does == "waits":
    time.sleep(120)
if does == "quiet":
    sys.stdout.flush(); time.sleep(120)
if rank == "0":
    os.makedirs(job["output"], exist_ok=True)
    open(os.path.join(job["output"], "adapter_model.safetensors"), "wb").write(b"weights")
'''


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def until(what, seconds: float = 20.0, every: float = 0.05):
    end = time.time() + seconds
    while time.time() < end:
        got = what()
        if got:
            return got
        time.sleep(every)
    raise AssertionError("it did not happen in time")


class PlaceTests(unittest.TestCase):
    GOOD = {"AGENTGATES_CLUSTER_KEY": KEY, "AGENTGATES_CLUSTER_MACHINES": "4", "AGENTGATES_CLUSTER_RANK": "2", "AGENTGATES_CLUSTER_HEAD": "10.0.0.1"}

    def test_a_machine_of_no_cluster(self):
        env = {"NUM_NODES": "4", "WORLD_SIZE": "8"}
        self.assertIsNone(C.place_of(env))
        self.assertEqual(env, {"NUM_NODES": "4", "WORLD_SIZE": "8"})

    def test_the_seller_s_names_and_a_provider_s(self):
        env = dict(self.GOOD)
        self.assertEqual(C.place_of(env), C.Place(4, 2, "10.0.0.1", 29500, bytes.fromhex(KEY)))
        self.assertNotIn("AGENTGATES_CLUSTER_KEY", env)
        env = {"AGENTGATES_CLUSTER_KEY": KEY, "NUM_NODES": "8", "NODE_RANK": "0", "PRIMARY_ADDR": "10.65.0.2", "MASTER_ADDR": "10.65.0.2", "MASTER_PORT": "29400",
               "WORLD_SIZE": "64", "NCCL_IB_HCA": "mlx5"}
        self.assertEqual(C.place_of(env), C.Place(8, 0, "10.65.0.2", 29500, bytes.fromhex(KEY)))
        # A process started on this machine alone is one, never one of 64.
        self.assertEqual(env, {"PRIMARY_ADDR": "10.65.0.2", "NCCL_IB_HCA": "mlx5"})
        for head in ("fdaa::1", "::1", "head-0.cluster.local"):
            self.assertEqual(C.place_of({**self.GOOD, "AGENTGATES_CLUSTER_HEAD": head}).head, head)

    def test_settings_that_do_not_add_up(self):
        for bad in ({"AGENTGATES_CLUSTER_KEY": "short"}, {"AGENTGATES_CLUSTER_MACHINES": "1"}, {"AGENTGATES_CLUSTER_MACHINES": ""}, {"AGENTGATES_CLUSTER_RANK": "4"},
                    {"AGENTGATES_CLUSTER_RANK": "-1"}, {"AGENTGATES_CLUSTER_HEAD": ""}, {"AGENTGATES_CLUSTER_HEAD": "10.0.0.1 --x"}, {"AGENTGATES_CLUSTER_PORT": "80"}):
            with self.assertRaises(SystemExit, msg=str(bad)):
                C.place_of({**self.GOOD, **bad})

    def test_what_a_job_s_processes_are_told(self):
        place = C.place_of(dict(self.GOOD))
        with unittest.mock.patch.object(C, "interface_to", return_value="ens1"), unittest.mock.patch.dict(os.environ, {"GLOO_SOCKET_IFNAME": "eth9"}):
            os.environ.pop("NCCL_SOCKET_IFNAME", None)
            self.assertEqual(place.env(8), {"NUM_NODES": "4", "NODE_RANK": "2", "GPUS_PER_NODE": "8", "MASTER_ADDR": "10.0.0.1", "MASTER_PORT": "29500", "NCCL_SOCKET_IFNAME": "=ens1"})
        cmd = launch.across(place, 8, "/data/jobs/j/job.json")
        self.assertEqual(cmd[1:], ["-m", "torch.distributed.run", "--nnodes", "4", "--nproc-per-node", "8", "--node-rank", "2", "--master-addr", "10.0.0.1",
                                   "--master-port", "29500", "--max-restarts", "0", launch.RUNNER, "/data/jobs/j/job.json"])


class NetworkTests(unittest.TestCase):
    """What a container allows and what its host bills, read once more by the
    second model in its second review."""

    class Limits:
        RLIMIT_MEMLOCK, RLIM_INFINITY = 8, -1

        def __init__(self, soft, hard):
            self.now, self.set = (soft, hard), []

        def getrlimit(self, kind):
            return self.now

        def setrlimit(self, kind, to):
            self.now = to
            self.set.append(to)

    def test_infiniband_only_where_its_memory_can_be_locked(self):
        ask = lambda limits, cards=("mlx5_0", "mlx5_1"), env=None: (launch.locked_memory(env := {} if env is None else env, list(cards), limits), env)  # noqa: E731
        words, env = ask(self.Limits(8 << 20, 8 << 20))
        self.assertIn("may lock 8 MB of memory", words)
        self.assertEqual(env, {"NCCL_IB_DISABLE": "1"})
        # Raised where the container allows it, and nothing said.
        free = self.Limits(8 << 20, -1)
        self.assertEqual(ask(free), (None, {}))
        self.assertEqual(free.now, (-1, -1))
        self.assertEqual(ask(self.Limits(-1, -1)), (None, {}))
        # No cards, or its seller chose already.
        self.assertEqual(ask(self.Limits(0, 0), cards=()), (None, {}))
        self.assertEqual(ask(self.Limits(0, 0), env={"NCCL_IB_DISABLE": "0"}), (None, {"NCCL_IB_DISABLE": "0"}))

    def test_what_the_machines_send_each_other_is_not_billed(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev, route = Path(tmp, "dev"), Path(tmp, "route")
            line = "{:>6}: {} 0 0 0 0 0 0 0 {} 0 0 0 0 0 0 0\n"
            dev.write_text("a\nb\n" + line.format("lo", 5, 5) + line.format("eth0", 100, 20) + line.format("eth1", 7000, 9000))
            route.write_text("Iface Destination Gateway\neth1 000010AC 00000000\neth0 00000000 010011AC\n")
            self.assertEqual((net_bytes(dev), net_bytes(dev, but="eth1")), (16120, 120))
            self.assertEqual(C.out_interface(route), "eth0")
        place = C.Place(2, 0, "10.0.0.1", 29500, bytes.fromhex(KEY))
        for reaches, out, want in (("eth1", "eth0", "eth1"), ("eth0", "eth0", None), (None, "eth0", None)):
            with unittest.mock.patch.object(C, "interface_to", lambda head: reaches), unittest.mock.patch.object(C, "out_interface", lambda: out):
                self.assertEqual(C.private_interface(place), want)


class WordsTests(unittest.TestCase):
    """Why a job ended, in words its owner reads."""

    # What PyTorch's launcher printed on a GPU machine whose process was
    # killed (Train your AI session 32's run on two machines), shortened.
    REPORT = """W1226 23:39:53 run.py:1100] Sending process 801 closing signal SIGTERM
torch.distributed.elastic.multiprocessing.errors.ChildFailedError:
=====================================================
/opt/train/trainer/run.py FAILED
-----------------------------------------------------
Failures:
[1]:
  rank      : 6 (local_rank: 2)
  exitcode  : -15 (pid: 803)
  traceback : Signal 15 (SIGTERM) received by PID 803
-----------------------------------------------------
Root Cause (first observed failure):
[0]:
  rank      : 7 (local_rank: 3)
  exitcode  : -9 (pid: 804)  (SIGKILL)
  error_file: <N/A>
  traceback : Signal 9 (SIGKILL) received by PID 804
=====================================================
"""

    def words(self, log: str, **stopped) -> str | None:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "log.txt").write_text(log)
            for rank, words in stopped.items():
                (Path(d) / f"stopped-{rank[1:]}.txt").write_text(words)
            return C.last_words(Path(d))

    def test_the_trainer_s_own_first(self):
        self.assertEqual(self.words(self.REPORT, r7="", r6="no prompt fits"), "no prompt fits")

    def test_a_process_the_system_killed(self):
        self.assertEqual(self.words(self.REPORT), "the system ended one of its processes (signal 9, SIGKILL): most often the machine's memory ran out")

    def test_a_process_with_a_reason_before_one_that_lost_it(self):
        lost = "RuntimeError: NCCL communicator was aborted on rank 0"
        self.assertEqual(self.words("", r0=lost, r3="CUDA out of memory"), "CUDA out of memory")
        self.assertEqual(self.words("", r0=lost, r3="Connection reset by peer"), lost)

    def test_the_last_line_that_says_something(self):
        self.assertEqual(self.words("one\nValueError: no such file\n\n=======\n---\n"), "ValueError: no such file")
        self.assertIsNone(self.words("\n====\n"))

    def test_the_machine_that_failed_not_the_ones_that_lost_it(self):
        lost = "RuntimeError: failed to get async error: invalid argument (run with NCCL_DEBUG=WARN for details)"
        self.assertEqual(C.reason("machine 2 of 2: out of memory", lost), "machine 2 of 2: out of memory")
        self.assertEqual(C.reason(f"machine 2 of 2: {lost}", "no prompt fits"), f"no prompt fits (machine 2 of 2: {lost})")
        self.assertEqual(C.reason("machine 2 of 2: a", "b"), "machine 2 of 2: a (this machine: b)")
        self.assertEqual(C.reason("machine 2 of 2: a", None), "machine 2 of 2: a")


class ClusterCase(unittest.TestCase):
    MACHINES = 3

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.out = self.root / "seen"
        self.out.mkdir()
        self.catalog, self.weights = fake_catalog(self.root)
        self.stand_in = self.root / "stand_in.py"
        self.stand_in.write_text(STAND_IN)
        env = unittest.mock.patch.dict(os.environ, {"CLUSTER_TEST_OUT": str(self.out), "AGENTGATES_DOOR_QUIET": "1"})
        env.start()
        self.addCleanup(env.stop)
        for name, value in (("BUSY_S", 0.2), ("HOLD_S", 0.5), ("STOP_GRACE_S", 3)):
            patch = unittest.mock.patch.object(C, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.place = C.Place(self.MACHINES, 0, "127.0.0.1", 29500, bytes.fromhex(KEY))
        self.door = Door(owner=OWNER, data_root=self.root / "first", catalog=self.catalog, api="http://127.0.0.1:9", version="test", gpus=[dict(H200)],
                         trainer=[sys.executable, str(self.stand_in)], downloader=Downloader(self.weights), place=self.place, gpu_mode={"cc": "unknown"})
        self.server = serve(self.door, 0, "127.0.0.1")
        self.front = self.server.server_address[1]  # the owner's door
        self.others = C.listen(self.door.cluster, None, host="127.0.0.1", port=0)
        self.port = self.others.server_address[1]  # the other machines'
        for server in (self.server, self.others):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        self.members: list[C.Member] = []
        self.rows = b'{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}\n' * 3
        import io
        self.door.files.put("rows.jsonl", io.BytesIO(self.rows), len(self.rows), hashlib.sha256(self.rows).hexdigest())

    def tearDown(self):
        for job_id in list(self.door.jobs.running):
            try:
                self.door.jobs.stop(job_id)
            except JobError:
                pass
        for m in self.members:
            m.over.set()
        for m in self.members:
            m.loop.join(15)
        until(lambda: not any(r["thread"].is_alive() for r in self.door.jobs.running.values()))
        for server in (self.server, self.others):
            server.shutdown()
            server.server_close()
        self.tmp.cleanup()

    def ready(self) -> bool:
        """Whether a job can run on every machine."""
        try:
            return len(self.door.cluster.pick(None, self.door.gpus)) == self.MACHINES
        except C.ClusterError:
            return False

    def join(self, rank: int, gpus=None, version: str = "test", key: str = KEY, clock=time.time) -> C.Member:
        place = C.Place(self.MACHINES, rank, "127.0.0.1", 29500, bytes.fromhex(key))
        down = Downloader(self.weights)
        m = C.Member(place, C.Head(place.key, "127.0.0.1", self.port, None), self.root / f"disk-{rank}", Models(self.catalog, self.root / f"disk-{rank}" / "m", downloader=down),
                     version=version, gpus=gpus or [dict(H200)], api="http://127.0.0.1:9", trainer=[sys.executable, str(self.stand_in)])
        m.down = down
        m.head.clock = clock
        m.loop = threading.Thread(target=m.run, daemon=True)
        m.loop.start()
        self.members.append(m)
        return m

    def whole(self):
        for rank in range(1, self.MACHINES):
            self.join(rank)
        until(self.ready)

    def start(self, name: str, **more) -> str:
        return self.door.jobs.start({"goal": "imitate", "base": "toy-1b", "data": ["rows.jsonl"], "name": name, **more})["id"]

    def seen(self, name: str, rank: int) -> dict:
        path = self.out / f"{name}-{rank}.json"
        until(path.exists)
        return json.loads(path.read_text())

    def ended(self, job_id: str, seconds: float = 25.0) -> dict:
        return until(lambda: (s := self.door.jobs.get(job_id))["state"] in ("done", "failed", "stopped") and s, seconds)

    def log(self, job_id: str) -> str:
        return (self.door.jobs.root / job_id / "log.txt").read_text()

    def bare(self, m: C.Member) -> bool:
        """Whether a machine holds nothing of a job."""
        return not any((m.root / d).exists() for d in ("jobs", "files", "opened-files"))


class JobTests(ClusterCase):
    def test_what_the_first_machine_cannot_answer_with_is_said_before_the_job(self):
        """Machines train on all their GPUs, and the first answers alone."""
        eight = [dict(H200)] * 8
        self.door.gpus = self.door.jobs.gpus = eight
        catalog = json.loads(self.catalog.read_text())
        catalog["models"][0].update(params=1_598_839_674_782, weights_bytes=864_720_000_000, layers=61, vocab=129280, moe=True, model_type="deepseek_v4",
                                    experts=384, expert_width=3072, hidden=7168, moe_layers=61, architecture="DeepseekV4ForCausalLM", quantized="fp8",
                                    heads=128, index_heads=64, streams=4)
        catalog["models"][0].pop("fits", None)
        self.door.models.catalog = catalog
        for rank in (1, 2):
            self.join(rank, gpus=eight)
        until(self.ready)
        checked = self.door.jobs.check({"goal": "imitate", "base": "toy-1b", "data": ["rows.jsonl"], "settings": {"bits": 4}})
        self.assertEqual((checked["parallel"]["gpus"], checked["parallel"]["bits"], checked["machines"]), (24, 4, 3))
        self.assertEqual(checked["note"], "toy-1b: these machines train it, and the first one, which answers alone, cannot: answering takes about 212 GB on each of its 8 GPUs, "
                                          "which hold 141. The trained adapter is yours to download and serve on larger GPUs")

    def test_a_job_waits_for_every_machine_then_runs_on_all(self):
        self.join(1)
        until(lambda: self.door.cluster.health()["here"] == 2)
        with self.assertRaises(JobError) as err:
            self.start("early")
        self.assertEqual((err.exception.status, err.exception.code), (409, "cluster_not_whole"))
        self.assertEqual(str(err.exception), "2 of this cluster's 3 machines can run it now and it asks for 3 (not here: number 3). "
                                             'Wait for it, or start it on those with "machines": 2')
        self.join(2)
        until(self.ready)
        job_id = self.start("all")
        done = self.ended(job_id)
        self.assertEqual(done["state"], "done", self.log(job_id))
        self.assertEqual(done["parallel"]["gpus"], 3)
        first = self.seen("all", 0)
        for rank in range(3):
            s = self.seen("all", rank)
            self.assertEqual(s["env"]["NODE_RANK"], str(rank))
            self.assertEqual({k: s["env"][k] for k in ("NUM_NODES", "GPUS_PER_NODE", "MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "AGENTGATES_CLUSTER_KEY")},
                             {"NUM_NODES": "3", "GPUS_PER_NODE": "1", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500", "WORLD_SIZE": None, "AGENTGATES_CLUSTER_KEY": None})
            self.assertEqual((s["gpus"], s["machines"], s["parallel"]), (3, 3, "replica"))
            self.assertEqual(s["data"], [hashlib.sha256(self.rows).hexdigest()])
            self.assertIn("model.safetensors", s["base"])
            home = str(self.root / "first") if rank == 0 else str(self.members[rank - 1].root)
            for p in s["paths"] + [s["env"]["FILES_DIR"], s["env"]["OUTPUT_DIR"], s["env"]["BASE_MODEL_DIR"]]:
                self.assertTrue(p.startswith(home + "/"), f"{p} is not under {home}")
        self.assertEqual(first["env"]["OUTPUT_DIR"], done["output"])
        self.assertEqual([o["name"] for o in self.door.jobs.outputs(job_id)], ["adapter_model.safetensors"])
        # Nothing of the job stays on the others; the base model does, and the
        # next job fetches nothing.
        for m in self.members:
            until(lambda: self.bare(m))
            self.assertTrue((m.root / "models" / "toy-1b" / "model.safetensors").is_file())
            m.down.calls.clear()
        self.assertTrue((self.root / "first" / "files" / "rows.jsonl").is_file())
        self.assertEqual(self.ended(self.start("again"))["state"], "done")
        self.assertEqual([m.down.calls for m in self.members], [[], []])

    def test_one_machine_s_failure_ends_the_job_on_all(self):
        self.whole()
        name = "one--0=waits--1=waits--2=fails"
        job_id = self.start(name)
        pids = [self.seen(name, r)["pid"] for r in (0, 1)]
        done = self.ended(job_id)
        self.assertEqual(done["state"], "failed")
        self.assertEqual(done["error"], "machine 3 of 3: CUDA out of memory on this one")
        self.assertIn("machine 3 of 3, the end of its log:", self.log(job_id))
        for pid in pids:
            until(lambda: not alive(pid))
        for m in self.members:
            until(lambda: self.bare(m))

    def test_the_first_machine_s_failure_ends_the_others(self):
        self.whole()
        name = "first--0=fails--1=waits--2=waits"
        job_id = self.start(name)
        pids = [self.seen(name, r)["pid"] for r in (1, 2)]
        done = self.ended(job_id)
        self.assertEqual((done["state"], done["error"]), ("failed", "CUDA out of memory on this one"))
        for pid in pids:
            until(lambda: not alive(pid))

    def test_a_machine_that_fails_once_the_model_is_written_is_only_said(self):
        self.whole()
        job_id = self.start("late--2=fails")
        done = self.ended(job_id)
        if done["state"] == "failed":
            # It failed before the first machine's processes had ended.
            self.assertIn("machine 3 of 3", done["error"])
        else:
            self.assertIn("what they wrote is kept; machine 3 of 3: CUDA out of memory", done["warning"])

    def test_its_owner_s_stop_ends_it_everywhere(self):
        self.whole()
        name = "stop--0=waits--1=waits--2=waits"
        job_id = self.start(name)
        pids = [self.seen(name, r)["pid"] for r in range(3)]
        self.door.jobs.stop(job_id)
        self.assertEqual(self.ended(job_id)["state"], "stopped")
        for pid in pids:
            until(lambda: not alive(pid))
        for m in self.members:
            until(lambda: self.bare(m))

    def test_a_machine_that_starts_again_ends_the_job(self):
        self.whole()
        name = "again--0=waits--1=waits--2=waits"
        job_id = self.start(name)
        for r in range(3):
            self.seen(name, r)
        gone = self.members.pop()
        gone.over.set()
        gone.loop.join(15)
        self.join(2)
        done = self.ended(job_id)
        self.assertEqual((done["state"], done["error"]), ("failed", "machine 3 of 3 started again while the job ran"))
        until(self.ready)
        self.assertEqual(self.ended(self.start("after"))["state"], "done")

    def test_a_silent_machine_ends_the_job(self):
        self.whole()
        name = "silent--0=waits--1=waits--2=waits"
        job_id = self.start(name)
        for r in range(3):
            self.seen(name, r)
        with unittest.mock.patch.object(C, "QUIET_S", 1.5):
            gone = self.members[1]
            gone.over.set()
            gone.loop.join(15)
            done = self.ended(job_id)
        self.assertEqual((done["state"], done["error"]), ("failed", "machine 3 of 3 was not heard from for a minute"))

    def test_a_machine_whose_first_one_is_gone_stops_its_work(self):
        self.whole()
        name = "alone--0=waits--1=waits--2=waits"
        self.start(name)
        pids = [self.seen(name, r)["pid"] for r in (1, 2)]
        with unittest.mock.patch.object(C, "QUIET_S", 1.5), unittest.mock.patch.object(C.Head, "next", side_effect=OSError("no route")):
            for pid in pids:
                until(lambda: not alive(pid))
            for m in self.members:
                until(lambda: self.bare(m))

    def test_machines_that_are_not_alike(self):
        self.join(1, gpus=[dict(H200), dict(H200)])
        self.join(2)
        until(lambda: self.door.cluster.health()["here"] == 3)
        with self.assertRaises(JobError) as err:
            self.start("odd")
        self.assertIn("machine 2 of 3 has 2 GPUs and the first one has 1", str(err.exception))
        # Left out by the owner, it holds nobody: the other two run it.
        job = self.ended(self.start("two", machines=2))
        self.assertEqual((job["state"], job["machines"], job["who"]), ("done", 2, [0, 2]))
        self.assertEqual([self.seen("two", r)["env"]["NUM_NODES"] for r in (0, 1)], ["2", "2"])
        self.assertIn("it runs on 2 of the cluster's 3 machines (numbers 1, 3)", self.log(job["id"]))
        self.assertEqual(self.door.status()["cluster"]["each"][1]["unlike"], "machine 2 of 3 has 2 GPUs and the first one has 1")

    def test_other_gpus_than_the_first_one_s(self):
        self.join(1, gpus=[{"name": "NVIDIA A100", "memoryGb": 80}])
        self.join(2)
        until(lambda: self.door.cluster.health()["here"] == 3)
        with self.assertRaises(JobError) as err:
            self.start("odd")
        self.assertIn("machine 2 of 3 has NVIDIA A100 GPUs and the first one has NVIDIA H200", str(err.exception))

    def test_a_lost_machine_holds_nobody(self):
        """One machine that never comes: the owner's jobs run on those here,
        or on the first alone (the second model's review, finding 2)."""
        self.join(2)
        until(lambda: self.door.cluster.health()["here"] == 2)
        job = self.ended(self.start("those", machines=2))
        self.assertEqual((job["state"], job["who"]), ("done", [0, 2]))
        job = self.ended(self.start("alone", machines=1))
        self.assertEqual((job["state"], job["who"], self.seen("alone", 0)["machines"]), ("done", [0], 1))
        run = self.door.jobs.start({"goal": "code", "data": [], "name": "own", "machines": 1, "code": {"run": "true"}})["id"]
        self.assertEqual(self.ended(run)["state"], "done")
        for bad, words in ((4, "this cluster has 3"), (0, "a whole number from 1"), (True, "a whole number from 1"), ("2", "a whole number from 1")):
            with self.assertRaises(JobError) as err:
                self.start("bad", machines=bad)
            self.assertIn(words, str(err.exception))

    def test_a_disk_too_full_is_said_before_anything_starts(self):
        self.whole()
        usage = C.shutil.disk_usage
        full = lambda p: usage(p)._replace(free=1 << 20) if "disk-2" in str(p) else usage(p)
        with unittest.mock.patch.object(C.shutil, "disk_usage", full):
            until(lambda: (self.door.cluster.members[2]["freeGb"] or 0) < 0.1)
            with self.assertRaises(JobError) as err:
                self.start("full")
        self.assertEqual(err.exception.code, "disk_full")
        self.assertRegex(str(err.exception), r"^machine 3 of 3 has 0\.0 GB free on its disk, and this job brings it 0\.0 GB$")

    def test_a_base_model_another_machine_cannot_have_ends_the_first_one_s_fetch(self):
        self.join(1)
        bad = self.join(2)
        bad.models.download = Downloader(self.weights, always_bad={"model.safetensors"})
        until(self.ready)
        slow, release = self.door.models.download, threading.Event()
        self.addCleanup(release.set)
        self.door.models.download = lambda url, dest, size: (release.wait(60), slow(url, dest, size))
        at = time.time()
        done = self.ended(self.start("fetch"))
        self.assertEqual((done["state"], done["error"]), ("failed", "machine 3 of 3: model.safetensors did not match its hash twice"))
        self.assertLess(time.time() - at, 10)

    def test_a_download_that_stops_moving_ends_the_job(self):
        self.join(1)
        stuck = self.join(2)
        release = threading.Event()
        self.addCleanup(release.set)
        stuck.models.download = lambda url, dest, size: release.wait(60)
        until(self.ready)
        with unittest.mock.patch.object(C, "STALL_S", 5), unittest.mock.patch.object(C, "net_bytes", return_value=0):
            done = self.ended(self.start("stuck"))
        self.assertEqual(done["state"], "failed")
        self.assertIn("machine 3 of 3: nothing of what it fetches has moved for", done["error"])

    def test_a_copy_that_breaks_off_goes_on(self):
        self.whole()
        self.rows = b'{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}\n' * 4000
        import io
        self.door.files.put("rows.jsonl", io.BytesIO(self.rows), len(self.rows), hashlib.sha256(self.rows).hexdigest())
        plain, broken = C.shutil.copyfileobj, []

        def breaks(src, dst, length=0):
            begun = src.tell()
            data = src.read()
            if len(data) > 1000 and len(broken) < 3:
                broken.append(begun)
                dst.write(data[: len(data) // 2])
                dst.flush()
                raise ConnectionResetError("cut")
            dst.write(data)

        with unittest.mock.patch.object(C.shutil, "copyfileobj", breaks):
            job_id = self.start("broken")
            self.assertEqual(self.ended(job_id)["state"], "done", self.log(job_id))
        self.assertEqual(len(broken), 3)
        self.assertTrue(any(b > 0 for b in broken), broken)  # gone on with, never begun again
        for rank in (1, 2):
            self.assertEqual(self.seen("broken", rank)["data"], [hashlib.sha256(self.rows).hexdigest()])

    def test_what_each_machine_s_code_writes_comes_back(self):
        self.whole()
        run = 'mkdir -p "$OUTPUT_DIR/shards" && echo "part $NODE_RANK" > "$OUTPUT_DIR/shards/shard-$NODE_RANK.pt" && echo "log $NODE_RANK" > "$OUTPUT_DIR/log.txt" && echo same > "$OUTPUT_DIR/config.json"'
        job_id = self.door.jobs.start({"goal": "code", "data": [], "name": "own", "code": {"run": run}})["id"]
        done = self.ended(job_id)
        self.assertEqual((done["state"], done.get("warning")), ("done", None), self.log(job_id))
        self.assertEqual([o["name"] for o in self.door.jobs.outputs(job_id)],
                         ["config.json", "log.txt", "machine-2/log.txt", "machine-3/log.txt", "shards/shard-0.pt", "shards/shard-1.pt", "shards/shard-2.pt"])
        self.assertEqual(self.door.jobs.output_file(job_id, "shards/shard-2.pt").read_text(), "part 2\n")
        self.assertIn("what the other machines wrote is copied back", self.log(job_id))
        for m in self.members:
            until(lambda: self.bare(m))

    def test_they_come_back_from_a_job_that_failed_or_was_stopped(self):
        self.whole()
        run = 'echo "part $NODE_RANK" > "$OUTPUT_DIR/shard-$NODE_RANK.pt"; echo x > "$CLUSTER_TEST_OUT/wrote-$NODE_RANK"; if [ "$NODE_RANK" = 1 ]; then sleep 1; echo "ValueError: no" ; exit 3; fi; sleep 60'
        job_id = self.door.jobs.start({"goal": "code", "data": [], "name": "own", "code": {"run": run}})["id"]
        done = self.ended(job_id)
        self.assertEqual((done["state"], done["error"]), ("failed", "machine 2 of 3: ValueError: no"))
        self.assertEqual([o["name"] for o in self.door.jobs.outputs(job_id)], ["shard-0.pt", "shard-1.pt", "shard-2.pt"])
        for r in range(3):
            (self.out / f"wrote-{r}").unlink()
        job_id = self.door.jobs.start({"goal": "code", "data": [], "name": "own", "code": {"run": run.replace("= 1 ]", "= 9 ]")}})["id"]
        until(lambda: all((self.out / f"wrote-{r}").exists() for r in range(3)))
        self.door.jobs.stop(job_id)
        self.assertEqual(self.ended(job_id)["state"], "stopped")
        self.assertEqual([o["name"] for o in self.door.jobs.outputs(job_id)], ["shard-0.pt", "shard-1.pt", "shard-2.pt"])

    def test_with_no_room_here_they_wait_there(self):
        self.whole()
        usage = C.shutil.disk_usage
        full = lambda p: usage(p)._replace(free=1 << 20) if str(p) == str(self.root / "first") else usage(p)
        run = 'echo "part $NODE_RANK" > "$OUTPUT_DIR/shard-$NODE_RANK.pt"'
        with lingering() as let_go:
            with unittest.mock.patch.object(C.shutil, "disk_usage", full):
                job_id = self.door.jobs.start({"goal": "code", "data": [], "name": "own", "code": {"run": run}})["id"]
                done = self.ended(job_id)
            self.assertEqual(done["state"], "done")
            self.assertIn("this machine's disk has no room for shard-", done["notCopied"])
            self.assertIn("It stays on them until another job starts", done["warning"])
            self.assertFalse(any(self.bare(m) for m in self.members))
            # Asked for again the moment the job reads done, its thread not over.
            self.assertTrue(self.door.jobs.running[job_id]["thread"].is_alive())
            let_go()
            self.door.jobs.gather(job_id)
        until(lambda: not self.door.jobs.get(job_id).get("notCopied"))
        self.assertEqual([o["name"] for o in self.door.jobs.outputs(job_id)], ["shard-0.pt", "shard-1.pt", "shard-2.pt"])
        for m in self.members:
            until(lambda: self.bare(m))
        with self.assertRaises(JobError):
            self.door.jobs.gather(job_id)

    def test_two_machines_that_send_one_name_at_once_keep_both(self):
        """The second model's second review, finding 2: both saw the name
        free, the later one wrote over the other, and its original was then
        deleted. The first machine wrote no file of that name."""
        self.whole()
        run = 'if [ "$NODE_RANK" != 0 ]; then head -c 3000000 /dev/zero | tr "\\0" "$NODE_RANK" > "$OUTPUT_DIR/optimizer.pt"; fi'
        place, met = C.Cluster._place_for, threading.Barrier(2)

        def together(cluster, *asked):
            got = place(cluster, *asked)
            try:
                met.wait(5)  # both have chosen before either writes
            except threading.BrokenBarrierError:
                pass
            return got

        with unittest.mock.patch.object(C.Cluster, "_place_for", together):
            job_id = self.door.jobs.start({"goal": "code", "data": [], "name": "own", "code": {"run": run}})["id"]
            done = self.ended(job_id)
        self.assertEqual((done["state"], done.get("warning")), ("done", None), self.log(job_id))
        files = {o["name"]: self.door.jobs.output_file(job_id, o["name"]).read_bytes()[:1] for o in self.door.jobs.outputs(job_id)}
        self.assertEqual(len(files), 2, files)
        self.assertEqual(sorted(files.values()), [b"1", b"2"])
        kept = next(n for n in files if n != "optimizer.pt")
        self.assertEqual(kept, f"machine-{int(files[kept]) + 1}/optimizer.pt")

    def test_the_others_are_waited_for_while_they_write(self):
        """Finding 3: a second machine that took longer than two minutes to
        save its part was cut short, and the job read "done"."""
        self.whole()
        slow = 'if [ "$NODE_RANK" = 1 ]; then for i in 1 2 3 4 5 6 7 8; do echo "$i" > "$OUTPUT_DIR/piece-$i.pt"; sleep 0.5; done; fi'
        with unittest.mock.patch.object(C, "STALL_S", 1.5), unittest.mock.patch.object(C, "SIGN_S", 0.1):
            job_id = self.door.jobs.start({"goal": "code", "data": [], "name": "own", "code": {"run": slow}})["id"]
            until(lambda: "waiting for what still runs" in self.door.jobs.get(job_id).get("phase", ""))
            done = self.ended(job_id)
            self.assertEqual((done["state"], done.get("warning")), ("done", None), self.log(job_id))
            self.assertEqual([o["name"] for o in self.door.jobs.outputs(job_id)], [f"piece-{i}.pt" for i in range(1, 9)])
            # One that writes nothing more is not waited for without end, and
            # what it wrote comes back.
            quiet = 'if [ "$NODE_RANK" = 1 ]; then echo x > "$OUTPUT_DIR/piece.pt"; sleep 60; fi'
            done = self.ended(self.door.jobs.start({"goal": "code", "data": [], "name": "own", "code": {"run": quiet}})["id"])
        self.assertEqual(done["state"], "done")
        self.assertIn("machine 2 of 3 was still running and wrote nothing for", done["warning"])
        self.assertEqual([o["name"] for o in self.door.jobs.outputs(done["id"])], ["piece.pt"])

    def test_a_stop_ends_the_wait_for_the_others(self):
        self.whole()
        run = 'if [ "$NODE_RANK" = 1 ]; then echo x > "$OUTPUT_DIR/piece.pt"; sleep 60; fi'
        job_id = self.door.jobs.start({"goal": "code", "data": [], "name": "own", "code": {"run": run}})["id"]
        until(lambda: "waiting for what still runs" in self.door.jobs.get(job_id).get("phase", ""))
        self.door.jobs.stop(job_id)
        self.assertEqual(self.ended(job_id)["state"], "stopped")
        self.assertEqual([o["name"] for o in self.door.jobs.outputs(job_id)], ["piece.pt"])

    def test_a_machine_that_started_again_is_left_out_and_named(self):
        """Finding 5: the job said "not copied" at every ask, though the
        other machines' files had come."""
        self.whole()
        usage = C.shutil.disk_usage
        full = lambda p: usage(p)._replace(free=1 << 20) if str(p) == str(self.root / "first") else usage(p)
        run = 'echo "part $NODE_RANK" > "$OUTPUT_DIR/shard-$NODE_RANK.pt"'
        with unittest.mock.patch.object(C.shutil, "disk_usage", full):
            job_id = self.door.jobs.start({"goal": "code", "data": [], "name": "own", "code": {"run": run}})["id"]
            self.assertTrue(self.ended(job_id)["notCopied"])
        gone = self.members.pop()
        gone.over.set()
        gone.loop.join(15)
        self.join(2)
        until(lambda: self.door.cluster.started_again(2))
        self.door.jobs.gather(job_id)
        until(lambda: not self.door.jobs.get(job_id).get("notCopied"))
        self.assertEqual(self.door.jobs.get(job_id)["warning"], "machine 3 started again, and what it wrote went with its copy of the job")
        self.assertEqual([o["name"] for o in self.door.jobs.outputs(job_id)], ["shard-0.pt", "shard-1.pt"])

    def test_an_error_before_the_copying_back_loses_nothing(self):
        self.whole()
        run = 'echo "part $NODE_RANK" > "$OUTPUT_DIR/shard-$NODE_RANK.pt"; echo x > "$CLUSTER_TEST_OUT/wrote-$NODE_RANK"; while [ ! -e "$CLUSTER_TEST_OUT/wrote-1" ] || [ ! -e "$CLUSTER_TEST_OUT/wrote-2" ]; do sleep 0.1; done'
        with unittest.mock.patch.object(J.Jobs, "_others_ended", side_effect=OSError("no space left")):
            job_id = self.door.jobs.start({"goal": "code", "data": [], "name": "own", "code": {"run": run}})["id"]
            done = self.ended(job_id)
        self.assertEqual((done["state"], done["error"]), ("failed", "OSError: no space left"))
        until(lambda: not self.door.jobs.running[job_id]["thread"].is_alive())
        self.assertEqual(self.door.jobs.get(job_id)["phase"], "failed")  # and no longer "copying back"
        self.assertEqual(len(self.door.jobs.outputs(job_id)), 3)

    def test_a_large_file_there_is_no_room_for_is_said_so(self):
        """Finding 8: the buyer read "broke off 6 times (Broken pipe)"."""
        self.whole()
        usage = C.shutil.disk_usage
        full = lambda p: usage(p)._replace(free=1 << 20) if str(p) == str(self.root / "first") else usage(p)
        run = 'if [ "$NODE_RANK" = 1 ]; then head -c 5000000 /dev/zero > "$OUTPUT_DIR/big.pt"; fi'
        sent = []
        read = C.Sent.read
        with unittest.mock.patch.object(C.shutil, "disk_usage", full), unittest.mock.patch.object(C, "ASKED_FROM", 1 << 20), \
                unittest.mock.patch.object(C.Sent, "read", lambda f, n=-1: (sent.append(n), read(f, n))[1]):
            job_id = self.door.jobs.start({"goal": "code", "data": [], "name": "own", "code": {"run": run}})["id"]
            done = self.ended(job_id)
        self.assertIn("this machine's disk has no room for big.pt", done["notCopied"])
        self.assertEqual(sent, [])  # not a byte of it was sent
        self.door.jobs.gather(job_id)
        until(lambda: not self.door.jobs.get(job_id).get("notCopied"))
        self.assertEqual([o["bytes"] for o in self.door.jobs.outputs(job_id)], [5000000])

    def test_a_machine_told_to_stop_lets_go_of_the_file_it_sends(self):
        """Finding 7: a job started right after a slow copying back was
        stopped failed, the machine not heard from while it sent."""
        halted = threading.Event()
        import io
        f = C.Sent(io.BytesIO(b"x" * 100), halted.is_set)
        self.assertEqual(len(f.read(10)), 10)
        halted.set()
        with self.assertRaises(C.ClusterError):
            f.read(10)

    def test_a_model_half_fetched_is_held_by_half(self):
        """Finding 4: a machine with 460 of 755 GB of a model was refused for
        want of room for all of it, at every start."""
        self.whole()
        base = self.door.models.dir_of("toy-1b").name
        c, m = self.door.cluster, self.members[0]
        part = m.models.root / "hf--big--model--0" / "model.safetensors.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(b"x" * (3 << 20))
        m.parts_at = -1e9
        until(lambda: c.members[1]["parts"].get("hf--big--model--0", 0) >= 3 << 20)
        self.assertNotIn(base, c.members[1]["parts"])
        with c.cond:
            c.members[1].update(freeGb=10.0, bases=set(), parts={"model": 9 * 10 ** 9})
        with unittest.mock.patch.object(c, "_here", lambda r: c.members.get(r)):
            self.assertIsNone(c.room([0, 1], "model", 15 * 10 ** 9, 0))
            with c.cond:
                c.members[1].update(freeGb=10.0, parts={})
            self.assertEqual(c.room([0, 1], "model", 15 * 10 ** 9, 0), "machine 2 of 3 has 10.0 GB free on its disk, and this job brings it 15.0 GB")

    def test_the_machines_it_names_instead_are_ones_that_train_it(self):
        """Finding 6: with one machine of eight lost, it said 7: GLM-5.3's 256
        experts do not divide by 56 GPUs."""
        gpus = [{"name": "NVIDIA B300", "memoryGb": 268}] * 8
        c = C.Cluster(C.Place(8, 0, "127.0.0.1", 29500, bytes.fromhex(KEY)), self.root / "eight", "test")
        now = time.monotonic()
        for r in range(1, 7):
            c.members[r] = {"boot": "0" * 8, "seen": now + 60, "moved": now, "net": None, "version": "test", "gpus": gpus, "freeGb": None, "bases": set(), "parts": {}, "report": None}
        self.door.gpus = self.door.jobs.gpus = gpus
        self.door.jobs.cluster = c
        catalog = json.loads(self.catalog.read_text())
        catalog["models"][0].update(params=753_329_940_480, weights_bytes=755_632_050_320, layers=78, vocab=154880, moe=True, model_type="glm_moe_dsa",
                                    experts=256, expert_width=2048, hidden=6144, moe_layers=75, architecture="GlmMoeDsaForCausalLM", quantized="fp8",
                                    heads=64, index_heads=32, streams=1)
        catalog["models"][0].pop("fits", None)
        self.door.models.catalog = catalog
        spec = {"goal": "imitate", "base": "toy-1b", "data": ["rows.jsonl"]}
        with self.assertRaises(JobError) as err:
            self.door.jobs.check(spec)
        self.assertEqual(str(err.exception), "7 of this cluster's 8 machines can run it now and it asks for 8 (not here: number 8). "
                                             'Wait for it, or start it on 4 of those with "machines": 4')
        with self.assertRaises(JobError) as err:
            self.door.jobs.check({**spec, "machines": 3})
        self.assertEqual(str(err.exception), "toy-1b does not train across 24 GPUs (24 x 268 GB): its 256 experts a layer do not divide by 24, so each GPU would gather every layer's "
                                             'as it works on it, more than it holds. It trains on 2 of these machines ("machines": 2)')
        self.assertEqual(self.door.jobs.check({**spec, "machines": 4})["parallel"]["gpus"], 32)
        # Any number runs the owner's own code.
        with self.assertRaises(JobError) as err:
            self.door.jobs.check({"goal": "code", "data": [], "code": {"run": "true"}})
        self.assertIn('start it on those with "machines": 7', str(err.exception))

    def test_another_machine_that_ends_badly_after_the_first_is_in_the_job_s_state(self):
        self.whole()
        run = 'if [ "$NODE_RANK" = 1 ]; then sleep 2; echo "ValueError: late"; exit 3; fi'
        done = self.ended(self.door.jobs.start({"goal": "code", "data": [], "name": "own", "code": {"run": run}})["id"])
        self.assertEqual(done["state"], "done")
        self.assertIn("machine 2 of 3: ValueError: late", done["warning"])

    def test_a_trainer_that_says_nothing_is_ended(self):
        self.whole()
        with unittest.mock.patch.object(J, "SILENT_FIRST_S", 2):
            name = "hung--0=quiet--1=quiet--2=quiet"
            job_id = self.start(name)
            pids = [self.seen(name, r)["pid"] for r in range(3)]
            done = self.ended(job_id)
        self.assertEqual(done["state"], "failed")
        self.assertIn("its trainer has said nothing for 0 minutes before its first step", done["error"])
        for pid in pids:
            until(lambda: not alive(pid))

    def test_a_clear_that_was_missed_leaves_nothing_running(self):
        self.whole()
        name = "old--0=waits--1=waits--2=waits"
        job_id = self.start(name)
        pids = [self.seen(name, r)["pid"] for r in (1, 2)]
        c = self.door.cluster
        with c.cond:  # the job ends and the next begins between two calls
            c.order_now = None
        with unittest.mock.patch.object(c, "clear"):
            self.door.jobs.stop(job_id)
            self.ended(job_id)
            self.assertEqual(self.ended(self.start("new"))["state"], "done")
        for pid in pids:
            until(lambda: not alive(pid))

    def test_strangers_at_the_owner_s_door_end_nothing(self):
        """Sixty-four connections that say nothing hold the door its owner
        uses, which is open to the internet; the machines call elsewhere (the
        second model's review, finding 1)."""
        self.whole()
        name = "held--0=waits--1=waits--2=waits"
        with unittest.mock.patch.object(C, "QUIET_S", 2.0):
            idle = [socket.create_connection(("127.0.0.1", self.front)) for _ in range(64)]
            try:
                job_id = self.start(name)
                for r in range(3):
                    self.seen(name, r)
                time.sleep(3)
                self.assertEqual(self.door.jobs.get(job_id)["state"], "training")
            finally:
                for c in idle:
                    c.close()

    def test_a_machine_whose_clock_is_wrong_goes_by_the_first_one_s(self):
        m = self.join(1, clock=lambda: time.time() - 4000)
        until(lambda: self.door.cluster.health()["here"] == 2)
        self.assertAlmostEqual(m.head.ahead, 4000, delta=5)

    def test_another_image(self):
        self.join(1)
        self.join(2, version="older")
        until(lambda: self.door.cluster.health()["here"] == 3)
        with self.assertRaises(JobError) as err:
            self.start("odd")
        self.assertIn("machine 3 of 3 runs another image (older)", str(err.exception))

    def test_the_owner_s_own_code_runs_on_every_machine(self):
        self.whole()
        run = 'echo "$NODE_RANK of $NUM_NODES at $MASTER_ADDR:$MASTER_PORT, $(wc -l < "$FILES_DIR/rows.jsonl") rows" > "$CLUSTER_TEST_OUT/code-$NODE_RANK"; echo x > "$OUTPUT_DIR/made-$NODE_RANK"'
        job_id = self.door.jobs.start({"goal": "code", "data": ["rows.jsonl"], "name": "own", "code": {"run": run}})["id"]
        self.assertEqual(self.ended(job_id)["state"], "done", self.log(job_id))
        got = [" ".join((self.out / f"code-{r}").read_text().split()) for r in range(3)]
        self.assertEqual(got, [f"{r} of 3 at 127.0.0.1:29500, 3 rows" for r in range(3)])
        self.assertEqual([o["name"] for o in self.door.jobs.outputs(job_id)], ["made-0", "made-1", "made-2"])

    def test_a_base_model_one_machine_cannot_fetch(self):
        self.join(1)
        bad = self.join(2)
        bad.models.download = Downloader(self.weights, always_bad={"model.safetensors"})
        until(self.ready)
        done = self.ended(self.start("fetch"))
        self.assertEqual((done["state"], done["error"]), ("failed", "machine 3 of 3: model.safetensors did not match its hash twice"))


class CallTests(ClusterCase):
    def ask(self, method: str, path: str, body: bytes = b"", header: str | None = None, port: int | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port or self.port, timeout=10)
        conn.request(method, path, body=body or None, headers={"X-Cluster-Auth": header} if header else {})
        res = conn.getresponse()
        raw = res.read()
        conn.close()
        return res.status, raw

    HELLO = json.dumps({"rank": 1, "boot": "0" * 8, "version": "test", "gpus": [H200], "order": None, "report": None, "hold": 0}).encode()

    def test_only_this_cluster_s_key_and_each_call_once(self):
        key = bytes.fromhex(KEY)
        good = C.sign(key, "POST", "/cluster/next", self.HELLO)
        self.assertEqual(self.ask("POST", "/cluster/next", self.HELLO, good), (200, b'{"order": null}'))
        self.assertEqual(self.ask("POST", "/cluster/next", self.HELLO, good)[0], 401)  # seen before
        for what, header, path, body in (
            ("none", None, "/cluster/next", self.HELLO),
            ("another cluster's", C.sign(bytes(32), "POST", "/cluster/next", self.HELLO), "/cluster/next", self.HELLO),
            ("another body's", C.sign(key, "POST", "/cluster/next", b"{}"), "/cluster/next", self.HELLO),
            ("another path's", C.sign(key, "POST", "/cluster/file", self.HELLO), "/cluster/next", self.HELLO),
            ("no such text", "x:y:z", "/cluster/next", self.HELLO),
        ):
            status, raw = self.ask("POST", path, body, header)
            self.assertEqual((status, json.loads(raw)["code"]), (401, "not_this_cluster"), what)
        for at in (-400, 400):
            status, raw = self.ask("POST", "/cluster/next", self.HELLO, C.sign(key, "POST", "/cluster/next", self.HELLO, at=time.time() + at))
            self.assertEqual((status, json.loads(raw)["code"]), (401, "clock"))
            self.assertAlmostEqual(json.loads(raw)["now"], time.time(), delta=5)
        self.assertIn("does not carry this cluster's key", str(self.door.status()["cluster"]["turnedAway"]))

    def test_nothing_of_a_body_is_read_before_the_key(self):
        for method, length, status in (("PUT", "1000000000", b"401"), ("PUT", "-1", b"411"), ("PUT", "x", b"411"), ("PUT", "9" * 30, b"411"), ("POST", str(C.BODY_MAX + 1), b"413")):
            with socket.create_connection(("127.0.0.1", self.port), timeout=5) as c:
                c.sendall(f"{method} /cluster/output HTTP/1.1\r\nHost: x\r\nX-Cluster-Auth: 1:{'0' * 32}:{'0' * 64}:{'0' * 64}\r\nContent-Length: {length}\r\n\r\n".encode())
                # Answered with no byte of it sent.
                self.assertEqual(c.recv(200).split(b" ")[1], status, length)

    def test_the_owner_s_door_knows_no_cluster_call(self):
        body = self.HELLO
        self.assertEqual(self.ask("POST", "/cluster/next", body, C.sign(bytes.fromhex(KEY), "POST", "/cluster/next", body), self.front)[0], 401)
        self.assertEqual(self.door.cluster.members, {})

    def test_a_large_cluster_has_room_for_every_machine_s_calls(self):
        for n in (2, 34, 512):
            c = C.Cluster(C.Place(n, 0, "127.0.0.1", 29500, bytes(32)), self.root / "x")
            server = C.listen(c, None, port=0)
            try:
                self.assertGreaterEqual(server.max_connections, 2 * n)
                self.assertEqual(server.server_address[0], "127.0.0.1")
            finally:
                server.server_close()

    def test_the_cluster_s_key_opens_nothing_of_the_owner_s(self):
        for path in ("/status", "/files", "/jobs"):
            self.assertEqual(self.ask("GET", path, b"", C.sign(bytes.fromhex(KEY), "GET", path), self.front)[0], 401)
            self.assertEqual(self.ask("GET", path, b"", C.sign(bytes.fromhex(KEY), "GET", path))[0], 404)

    def test_a_file_is_named_by_its_place_in_the_newest_order_alone(self):
        c = self.door.cluster
        rows = self.door.files.path("rows.jsonl")
        first = c.order("files", "j_0000000000", [0, 1], [rows])

        def get(order, n):
            path = f"/cluster/file?order={order}&n={n}"
            return self.ask("GET", path, b"", C.sign(bytes.fromhex(KEY), "GET", path))

        self.assertEqual(get(first, 0), (200, self.rows))
        self.assertEqual([get(first, n)[0] for n in (1, -1, "../../etc/passwd")], [409, 409, 409])
        c.clear("j_0000000000")
        self.assertEqual(get(first, 0)[0], 409)
        outside = self.root / "outside.txt"
        outside.write_text("not the machine's")
        (self.door.files.root / "link").symlink_to(outside)
        for bad in (outside, self.door.files.root / "link", self.door.files.root):
            with self.assertRaises(C.ClusterError):
                c.order("files", "j_0000000000", [0, 1], [bad])

    def test_a_machine_gives_back_inside_the_job_s_output_alone(self):
        c = self.door.cluster
        order = c.order("gather", "j_0000000000", [0, 1])

        def give(name, body=b"made", rank=1, order=order):
            path = f"/cluster/output?order={order}&rank={rank}&name={name}"
            return self.ask("PUT", path, body, C.sign(bytes.fromhex(KEY), "PUT", path, body))

        self.assertEqual(give("a/b.pt"), (200, b'{"kept": "a/b.pt"}'))
        self.assertEqual(give("a/b.pt"), (200, b'{"kept": "a/b.pt"}'))  # its answer lost, sent again
        self.assertEqual(give("a/b.pt", b"other"), (200, b'{"kept": "machine-2/a/b.pt"}'))
        out = self.root / "first" / "jobs" / "j_0000000000" / "output"
        self.assertEqual(((out / "a/b.pt").read_bytes(), (out / "machine-2/a/b.pt").read_bytes()), (b"made", b"other"))
        for bad in ("../x", "/etc/x", "a/../../x", ""):
            self.assertEqual(give(bad)[0], 409, bad)
        for rank in (0, 2, "x"):
            self.assertEqual(give("c", rank=rank)[0], 409, rank)
        path = f"/cluster/output?order={order}&rank=1&name=d"
        self.assertEqual(self.ask("PUT", path, b"changed", C.sign(bytes.fromhex(KEY), "PUT", path, b"made"))[0], 409)
        self.assertFalse((out / "d").exists())
        c.clear("j_0000000000")
        self.assertEqual(give("e")[0], 409)

    def test_a_machine_writes_inside_its_own_folder_alone(self):
        m = self.join(1)
        for bad in ("../x", "/etc/x", "a/../../x", "."):
            with self.assertRaises(C.ClusterError):
                m._inside(bad)
        root = "/data"
        self.assertEqual(m._own({"a": "/data/jobs/x", "b": ["/database/x", "/data", 3], "c": {"d": None}}, root),
                         {"a": f"{m.root}/jobs/x", "b": ["/database/x", str(m.root), 3], "c": {"d": None}})

    def test_a_call_that_names_no_such_machine(self):
        for bad in ({"rank": 0}, {"rank": 3}, {"rank": True}, {"rank": "1"}, {"boot": "zz"}, {"gpus": None}):
            body = json.dumps({**json.loads(self.HELLO), **bad}).encode()
            self.assertEqual(self.ask("POST", "/cluster/next", body, C.sign(bytes.fromhex(KEY), "POST", "/cluster/next", body))[0], 409, str(bad))
        self.assertEqual(self.door.cluster.members, {})

    def test_health_says_how_many_are_here(self):
        status, raw = self.ask("GET", "/health", port=self.front)
        self.assertEqual(json.loads(raw)["cluster"], {"machines": 3, "here": 1})
        self.whole()
        self.assertEqual(json.loads(self.ask("GET", "/health", port=self.front)[1])["cluster"], {"machines": 3, "here": 3})
        self.assertEqual([(e["machine"], e["here"], len(e["gpus"])) for e in self.door.status()["cluster"]["each"]], [(1, True, 1), (2, True, 1), (3, True, 1)])


try:
    import cryptography  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, "the image's certificate library is not here")
class PinnedTests(ClusterCase):
    """The first machine's https key, checked before anything is sent."""

    def test_the_key_it_was_told_and_no_other(self):
        from door.tlsdoor import make_door_key

        key, other = make_door_key(), make_door_key()
        server = C.listen(self.door.cluster, key, host="127.0.0.1", port=0, tls_folder=str(self.root))
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            body = json.loads(CallTests.HELLO)
            self.assertEqual(C.Head(bytes.fromhex(KEY), "127.0.0.1", port, key.pin).next(body, 0), {"order": None})
            self.door.cluster.members.clear()
            with self.assertRaises(C.ClusterError) as err:
                C.Head(bytes.fromhex(KEY), "127.0.0.1", port, other.pin).next(body, 0)
            self.assertIn("its https key is not this cluster's", str(err.exception))
            self.assertEqual(self.door.cluster.members, {})
        finally:
            server.shutdown()
            server.server_close()


class NetworkName(unittest.TestCase):
    """The log says which network the machines used, by what NCCL took and not
    by what it looked at (trainer/run.py network_used, read without PyTorch)."""

    @classmethod
    def setUpClass(cls):
        import ast
        import re

        tree = ast.parse((HERE.parent / "trainer" / "run.py").read_text("utf-8"))
        kept = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "network_used"]
        scope: dict = {"re": re, "Path": Path}
        exec(compile(ast.Module(kept, []), "run.py", "exec"), scope)  # noqa: S102 - our own file
        cls.used = staticmethod(scope["network_used"])

    def said(self, *lines: str) -> str | None:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "nccl-7.txt").write_text("".join(f"box:7:9 [0] NCCL INFO {x}\n" for x in lines))
            return self.used(d)

    TCP = "NET/Socket : Using [0]eth1:fd00::2<0>"

    def test_cards_that_are_used(self):
        ib = "NET/IB : Using [0]mlx5_0:1/IB [1]mlx5_3:1/IB [RO]; OOB ens1:10.0.0.1<0>"
        for took in ((), ("Using network IB",), ("Using network IBext_v10",), ("Initialized NET plugin IB", "Assigned NET plugin IB to comm")):
            self.assertEqual(self.said("Bootstrap: Using ens1:10.0.0.1<0>", ib, *took), "InfiniBand or RoCE (mlx5_0, mlx5_3)", took)

    def test_no_card_is_tcp_whatever_the_library_writes(self):
        empty = "NET/IB : Using [RO]; OOB eth1:fd00::2<0>"
        for took in ((), ("Using network Socket",), ("Assigned NET plugin Socket to comm",)):
            for looked in ((), ("NET/IB : No device found.",), ("NET/IB : No device found.", empty)):
                self.assertEqual(self.said(*looked, self.TCP, *took), "TCP ([0]eth1:fd00::2<0>)", (looked, took))

    def test_cards_there_and_left_alone_are_tcp(self):
        self.assertEqual(self.said("NET/IB : Using [0]mlx5_0:1/IB [RO]; OOB eth1:10.0.0.1<0>", self.TCP, "Using network Socket"), "TCP ([0]eth1:fd00::2<0>)")

    def test_another_maker_s_and_none(self):
        self.assertEqual(self.said("Using network AWS Libfabric"), "AWS Libfabric")
        self.assertIsNone(self.said("Bootstrap: Using ens1:10.0.0.1<0>"))


if __name__ == "__main__":
    unittest.main()
