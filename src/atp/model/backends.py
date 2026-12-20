"""Inference backends. Importing this module needs no GPU package.

vLLM runs as a separate server process in its own virtual environment, so that Colab's packages (and the notebook's
Python version) stay untouched. Episodes are threads that send one blocking request at a time; the server batches all
concurrent requests continuously. Every request carries its own seed."""
from __future__ import annotations

import importlib
import importlib.metadata as md
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from .interfaces import GenerationRequest, GenerationResult

MODEL_ID = "Goedel-LM/Goedel-Prover-V2-8B"
MODEL_REVISION = "dfd02e6271a58375dfbf3ece0175277cf6b6a89a"      # Hugging Face commit, checked 2026-12-13
VENV = Path("/content/vllm_env")

# Tried in order. Metadata checked on PyPI on 2026-12-13. `exclude_newer` freezes every transitive dependency.
VLLM_CANDIDATES = [
    {"vllm": "0.34.0", "torch": "2.14.0 (CUDA 13.0)", "min_cuda": 13.0, "python": "3.12",
     "exclude_newer": "2026-12-01T00:00:00Z", "fp8": "fp8_per_tensor"},
    {"vllm": "0.19.1", "torch": "2.10.0 (CUDA 12.8)", "min_cuda": 12.0, "python": "3.12",
     "exclude_newer": "2026-05-01T00:00:00Z", "fp8": "fp8", "bnb": "0.49.2"},      # last pinned version with built-in NF4
]
KERNEL_BNB = "0.50.2"                     # Transformers fallback only; has CUDA 12.x and 13.x libraries
KV_BYTES_PER_TOKEN = 36 * 8 * 128 * 2 * 2  # layers x KV heads x head size x (key, value) x 16 bit


class BackendError(RuntimeError):
    pass


def probe_dependencies(packages=("torch", "transformers", "vllm", "bitsandbytes", "accelerate")) -> dict:
    """Installed versions, without importing heavy modules or touching a GPU."""
    out = {}
    for p in packages:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def gpu_info() -> dict | None:
    if not shutil.which("nvidia-smi"):
        return None
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    name, total, used, drv = [x.strip() for x in r.stdout.splitlines()[0].split(",")]
    head = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    m = re.search(r"CUDA(?: UMD)? Version:\s*([\d.]+)", head)
    return {"name": name, "memory_total_mib": int(float(total)), "memory_used_mib": int(float(used)), "driver": drv,
            "cuda": float(".".join(m.group(1).split(".")[:2])) if m else None}


def choose_profile(gpu: dict | None) -> dict:
    """Backend and precision from the GPU that is really there. One profile is used for all systems of a run."""
    if gpu is None:
        raise BackendError("No GPU found. In Colab choose Runtime > Change runtime type > A100 (or L4).")
    gb, name = gpu["memory_total_mib"] / 1024, gpu["name"]
    if gb >= 38:
        n = 72 if gb >= 75 else 28                      # about 390k / 130k tokens of KV cache (estimate)
        return {"backend": "vllm", "precision": "bf16", "max_num_seqs": n, "concurrency": n + 16, "gpu_memory_utilization": 0.92}
    if gb >= 21 and "T4" not in name and "P100" not in name and "V100" not in name:
        return {"backend": "vllm", "precision": "fp8", "max_num_seqs": 14, "concurrency": 22, "gpu_memory_utilization": 0.92}
    hf = {"backend": "hf", "precision": "nf4", "max_num_seqs": 4, "concurrency": 4, "gpu_memory_utilization": None}
    if "T4" in name:                                    # 4-bit weights leave room for about 45k tokens of KV cache (estimate)
        return {"backend": "vllm", "precision": "nf4", "dtype": "float16", "max_num_seqs": 12, "concurrency": 12,
                "gpu_memory_utilization": 0.9, "fallback": hf, "note": "run the throughput benchmark before the pilot"}
    return hf


# ------------------------------------------------------------------ installation
def install_vllm(gpu: dict, venv: Path = VENV, log: Path = Path("/content/vllm_install.log"), skip: tuple = (),
                 nf4: bool = False) -> dict:
    """Create the isolated environment; returns the installed candidate. Verified by importing vLLM and torch on the GPU."""
    marker = venv / "atp_installed.json"
    if marker.exists():
        got = json.loads(marker.read_text())
        if got["vllm"] not in skip and (not nf4 or got["installed"].get("bitsandbytes")):
            return got
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], capture_output=True, text=True)
    if r.returncode:
        raise BackendError(f"uv could not be installed: {r.stderr[-800:]}")
    uv = [sys.executable, "-m", "uv"]
    errors = []
    for c in VLLM_CANDIDATES:
        if nf4 and not c.get("bnb"):
            continue
        if c["vllm"] in skip or (gpu.get("cuda") and gpu["cuda"] < c["min_cuda"]):
            errors.append(f"{c['vllm']}: skipped (driver CUDA {gpu.get('cuda')})")
            continue
        shutil.rmtree(venv, ignore_errors=True)
        with open(log, "a") as fh:
            ok = subprocess.run([*uv, "venv", "--python", c["python"], str(venv)], stdout=fh, stderr=fh).returncode == 0
            ok = ok and subprocess.run([*uv, "pip", "install", "--python", str(venv / "bin/python"), "--exclude-newer",
                                        c["exclude_newer"], f"vllm=={c['vllm']}",
                                        *([f"bitsandbytes=={c['bnb']}"] if nf4 else [])], stdout=fh, stderr=fh).returncode == 0
        if ok:
            r = subprocess.run([str(venv / "bin/python"), "-c",
                                "import json,torch,vllm,transformers;assert torch.cuda.is_available();"
                                "torch.ones(8,device='cuda').sum().item();b=None\n"
                                + ("import bitsandbytes as B;b=B.__version__\n"          # a real 4-bit operation on this GPU
                                   "q,s=B.functional.quantize_4bit(torch.ones(64,64,device='cuda'),quant_type='nf4')\n"
                                   "assert abs(B.functional.dequantize_4bit(q,s).mean().item()-1)<0.1\n" if nf4 else "") +
                                "print('@@'+json.dumps({'vllm':vllm.__version__,'torch':torch.__version__,"
                                "'cuda':torch.version.cuda,'transformers':transformers.__version__,'bitsandbytes':b}))"],
                               capture_output=True, text=True)
            if r.returncode == 0 and "@@" in r.stdout:
                got = {**c, "installed": json.loads(r.stdout.split("@@")[-1])}
                freeze = subprocess.run([*uv, "pip", "freeze", "--python", str(venv / "bin/python")], capture_output=True, text=True)
                got["freeze"] = freeze.stdout.split()
                marker.write_text(json.dumps(got))
                return got
            errors.append(f"{c['vllm']}: import check failed: {r.stderr[-600:]}")
        else:
            errors.append(f"{c['vllm']}: installation failed, see {log}")
    raise BackendError("vLLM could not be installed:\n" + "\n".join(errors))


def download_model(dest: str = "/content/hf_cache") -> str:
    """Weights go to the local VM disk only, never to Drive."""
    from huggingface_hub import snapshot_download
    for attempt in range(4):                        # finished files are kept, so a retry continues the download
        try:
            return snapshot_download(MODEL_ID, revision=MODEL_REVISION, cache_dir=dest,
                                     allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"])
        except Exception as exc:  # noqa: BLE001
            if attempt == 3:
                raise BackendError(f"Model download failed: {type(exc).__name__}: {exc}") from exc
            print(f"Model download interrupted ({type(exc).__name__}); continuing ...")
            time.sleep(15)


# ------------------------------------------------------------------ vLLM server
class VLLMServer:
    name = "vllm"

    def __init__(self, model_path: str, profile: dict, install: dict, max_context: int, port: int = 8011,
                 log: Path = Path("/content/vllm_server.log"), request_timeout: float = 3600, venv: Path = VENV,
                 attention: str | None = None):
        self.model_path, self.profile, self.install, self.max_context = model_path, profile, install, max_context
        self.port, self.log, self.request_timeout, self.venv = port, Path(log), request_timeout, venv
        self.attention = attention
        self.proc, self.load_seconds = None, None

    def start(self, timeout: float = 1500) -> "VLLMServer":
        if self.healthy():
            raise BackendError(f"Port {self.port} is already in use by another server; call stop() or restart the runtime.")
        cmd = [str(self.venv / "bin/vllm"), "serve", self.model_path, "--served-model-name", "prover", "--host", "127.0.0.1",
               "--port", str(self.port), "--dtype", self.profile.get("dtype", "bfloat16"), "--max-model-len", str(self.max_context),
               "--max-num-seqs", str(self.profile["max_num_seqs"]), "--gpu-memory-utilization",
               str(self.profile["gpu_memory_utilization"]), "--generation-config", "vllm", "--seed", "0"]
        if self.profile["precision"] == "fp8":
            cmd += ["--quantization", self.install["fp8"]]
        if self.profile["precision"] == "nf4":         # quantized while loading, from the same downloaded files
            cmd += ["--quantization", "bitsandbytes", "--enforce-eager"]
        if self.attention:
            cmd += ["--attention-backend", self.attention]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "MPL"))}
        env.update({"VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1", "PATH": f"{self.venv}/bin:" + env.get("PATH", "")})
        t0 = time.monotonic()
        with open(self.log, "ab") as fh:
            self.proc = subprocess.Popen(cmd, stdout=fh, stderr=fh, env=env, start_new_session=True)
        while time.monotonic() - t0 < timeout:
            if self.proc.poll() is not None:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)      # helper processes may still hold GPU memory
                except OSError:
                    pass
                time.sleep(5)
                raise BackendError(f"vLLM stopped while starting (exit {self.proc.returncode}):\n{self.log_tail()}")
            if self.healthy():
                self.load_seconds = round(time.monotonic() - t0, 1)
                return self
            time.sleep(2)
        self.stop()
        raise BackendError(f"vLLM did not become ready in {timeout:.0f}s:\n{self.log_tail()}")

    def log_tail(self, n: int = 3000) -> str:
        return self.log.read_text(errors="replace")[-n:] if self.log.exists() else ""

    def stop(self) -> None:
        p, self.proc = self.proc, None
        if p and p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)

    def _http(self, path: str, body: dict | None = None, timeout: float = 30):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", headers={"Content-Type": "application/json"},
                                     data=json.dumps(body).encode() if body is not None else None)
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (local server)
            return r.read().decode()

    def healthy(self) -> bool:
        try:
            self._http("/health", timeout=3)
            return True
        except Exception:  # noqa: BLE001
            return False

    def count_tokens(self, messages) -> int:
        msgs = [{"role": r, "content": c} for r, c in messages]
        return int(json.loads(self._http("/tokenize", {"model": "prover", "messages": msgs,
                                                       "add_generation_prompt": True}, 120))["count"])

    def generate(self, requests) -> list[GenerationResult]:
        if len(requests) > 1:
            out: list = [None] * len(requests)

            def one(i):
                try:
                    out[i] = self._one(requests[i])
                except Exception as exc:  # noqa: BLE001 - re-raised below in the calling thread
                    out[i] = exc
            ts = [threading.Thread(target=one, args=(i,)) for i in range(len(requests))]
            [t.start() for t in ts]
            [t.join() for t in ts]
            for x in out:
                if isinstance(x, Exception):
                    raise x
            return out
        return [self._one(r) for r in requests]

    def _one(self, r: GenerationRequest) -> GenerationResult:
        body = {"model": "prover", "messages": [{"role": a, "content": b} for a, b in r.messages],
                "max_completion_tokens": r.max_new_tokens, "temperature": r.sampling.temperature, "top_p": r.sampling.top_p,
                "top_k": r.sampling.top_k if r.sampling.top_k else -1, "seed": r.seed, "return_token_ids": True}
        t0 = time.monotonic()
        for attempt in range(3):
            try:
                o = json.loads(self._http("/v1/chat/completions", body, self.request_timeout))
                break
            except urllib.error.HTTPError as exc:
                raise BackendError(f"vLLM rejected the request ({exc.code}): {exc.read()[:500]!r}") from exc
            except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
                if attempt == 2 or self.proc is None or self.proc.poll() is not None:
                    raise BackendError(f"vLLM server not reachable: {exc}\n{self.log_tail(1500)}") from exc
                time.sleep(5)
        ch = o["choices"][0]
        n, ids = o["usage"]["completion_tokens"], ch.get("token_ids")
        if ids is None or len(ids) != n:
            raise BackendError(f"Token accounting is inconsistent: usage {n}, returned ids {None if ids is None else len(ids)}")
        return GenerationResult(r.request_id, ch["message"].get("content") or "", ids, o["usage"]["prompt_tokens"],
                                ch["finish_reason"], time.monotonic() - t0, self.name)

    def generated_total(self) -> float | None:
        """Server-side counter, used to measure aggregate throughput."""
        try:
            txt = self._http("/metrics", timeout=10)
        except Exception:  # noqa: BLE001
            return None
        v = re.findall(r"^vllm:generation_tokens_total(?:\{[^}]*\})?\s+([\d.eE+]+)", txt, re.M)
        return sum(map(float, v)) if v else None

    def describe(self) -> dict:
        i = self.install.get("installed", {})
        return {"backend": "vllm", "model": MODEL_ID, "revision": MODEL_REVISION, "precision": self.profile["precision"],
                "max_context": self.max_context, **{k: i.get(k) for k in ("vllm", "torch", "cuda", "transformers")},
                **({"bitsandbytes": i.get("bitsandbytes")} if self.profile["precision"] == "nf4" else {})}


# ------------------------------------------------------------------ Transformers
def ensure_bitsandbytes() -> None:
    """Colab does not ship bitsandbytes. Transformers remembers at import time that it is missing, hence the restart hint."""
    if probe_dependencies(("bitsandbytes",))["bitsandbytes"] is None:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"bitsandbytes=={KERNEL_BNB}"],
                           capture_output=True, text=True)
        if r.returncode:
            raise BackendError(f"bitsandbytes could not be installed: {r.stderr[-800:]}")
        importlib.invalidate_caches()
    from transformers.utils import is_bitsandbytes_available
    if not is_bitsandbytes_available():
        raise BackendError("bitsandbytes is installed now, but this session still remembers it as missing. Use Runtime > Restart "
                           "session, then run Sections 1 and 5 again. The downloaded model stays on the disk.")


class HFGenerator:
    """Reference/fallback backend. Requests arriving together are batched; each row samples with its own seed."""
    name = "hf"

    def __init__(self, model_path: str, precision: str = "bf16", max_context: int = 32768, max_batch: int = 4):
        import torch
        if precision == "nf4":
            ensure_bitsandbytes()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.precision, self.max_context, self.max_batch = torch, precision, max_context, max_batch
        t0 = time.monotonic()
        self.tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
        kw: dict = {"device_map": {"": 0}}
        dtype = torch.bfloat16
        if precision == "nf4":
            from transformers import BitsAndBytesConfig
            bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            dtype = torch.bfloat16 if bf16 else torch.float16      # also for the parts that are not quantized
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype)
        kw["torch_dtype"] = dtype
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **kw).eval()
        self.load_seconds = round(time.monotonic() - t0, 1)
        free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
        self.kv_tokens = int(free * 0.8 / KV_BYTES_PER_TOKEN) or max_context * max_batch
        self._lock, self._queue, self._cv = threading.Lock(), [], threading.Condition()

    def healthy(self) -> bool:
        return True

    def stop(self) -> None:
        self.model = None
        self.torch.cuda.empty_cache()

    def _ids(self, messages) -> list[int]:
        text = self.tok.apply_chat_template([{"role": r, "content": c} for r, c in messages], tokenize=False,
                                            add_generation_prompt=True)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def count_tokens(self, messages) -> int:
        return len(self._ids(messages))

    def generate(self, requests) -> list[GenerationResult]:
        """Micro-batching: callers queue their request; whoever gets the lock runs everything that is waiting."""
        slots = [{"r": r, "out": None} for r in requests]
        with self._cv:
            self._queue += slots
        while any(s["out"] is None for s in slots):
            with self._lock:
                if all(s["out"] is not None for s in slots):
                    break
                time.sleep(0.2)
                with self._cv:
                    k = self._fit([s["r"] for s in self._queue[:self.max_batch]])
                    batch, self._queue = self._queue[:k], self._queue[k:]
                try:
                    for s, o in zip(batch, self._run([s["r"] for s in batch])):
                        s["out"] = o
                except Exception as exc:  # noqa: BLE001
                    for s in batch:
                        s["out"] = exc
        for s in slots:
            if isinstance(s["out"], Exception):
                raise s["out"]
        return [s["out"] for s in slots]

    def _fit(self, reqs) -> int:
        """How many of the waiting requests fit into GPU memory together (rows are padded to the longest one)."""
        n = len(reqs)
        while n > 1 and n * (max(len(self._ids(r.messages)) for r in reqs[:n])
                             + max(r.max_new_tokens for r in reqs[:n])) > self.kv_tokens:
            n -= 1
        return n

    def _run(self, reqs) -> list[GenerationResult]:
        torch = self.torch
        ids = [self._ids(r.messages) for r in reqs]
        width, dev = max(map(len, ids)), self.model.device
        pad = self.tok.pad_token_id
        inp = torch.tensor([[pad] * (width - len(x)) + x for x in ids], device=dev)
        mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in ids], device=dev)
        gens = [torch.Generator(dev).manual_seed(r.seed) for r in reqs]
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])

        def sample(_, scores):                              # temperature, top-k, top-p, then Gumbel noise per row
            out = torch.full_like(scores, float("-inf"))
            for i, r in enumerate(reqs):
                s = scores[i].float() / max(r.sampling.temperature, 1e-5)
                if r.sampling.top_k:
                    s[s < torch.topk(s, r.sampling.top_k).values[-1]] = float("-inf")
                v, ix = torch.sort(s, descending=True)
                p = torch.softmax(v, -1)
                v[(p.cumsum(-1) - p) > r.sampling.top_p] = float("-inf")
                u = torch.rand(v.shape, generator=gens[i], device=dev).clamp_(1e-20, 1 - 1e-7)
                out[i, ix[torch.argmax(v - torch.log(-torch.log(u)))]] = 0.0
            return out

        def stop(seq):
            n = seq.shape[1] - width
            return torch.tensor([n >= r.max_new_tokens for r in reqs], device=dev)

        from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

        class Sample(LogitsProcessor):
            def __call__(self, input_ids, scores):
                return sample(input_ids, scores)

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **_kw):
                return stop(input_ids)

        t0 = time.monotonic()
        with torch.inference_mode():
            seq = self.model.generate(input_ids=inp, attention_mask=mask, do_sample=False, temperature=None, top_p=None,
                                      top_k=None, max_new_tokens=max(r.max_new_tokens for r in reqs), pad_token_id=pad,
                                      logits_processor=LogitsProcessorList([Sample()]),
                                      stopping_criteria=StoppingCriteriaList([Stop()]))
        dt, res = time.monotonic() - t0, []
        for r, x, row in zip(reqs, ids, seq[:, width:].tolist()):
            row = row[:r.max_new_tokens]
            k = next((i for i, t in enumerate(row) if t in eos), None)
            row = row if k is None else row[:k + 1]          # the end token counts, as in vLLM's usage
            res.append(GenerationResult(r.request_id, self.tok.decode(row, skip_special_tokens=True), row, len(x),
                                        "length" if k is None else "stop", dt, self.name))
        return res

    def generated_total(self):
        return None

    def describe(self) -> dict:
        v = probe_dependencies()
        return {"backend": "hf", "model": MODEL_ID, "revision": MODEL_REVISION, "precision": self.precision,
                "max_context": self.max_context, **{k: v[k] for k in ("torch", "transformers", "bitsandbytes")}}


def start_backend(profile: dict, max_context: int, model_path: str | None = None, gpu: dict | None = None):
    """Start the backend of `profile`. A vLLM version that installs but cannot serve is replaced by the next candidate."""
    model_path = model_path or download_model()
    if profile["backend"] == "hf":
        b = HFGenerator(model_path, profile["precision"], max_context, profile["max_num_seqs"])
        b.profile = profile
        return b
    if profile["precision"] == "nf4":
        return _start_nf4(model_path, profile, max_context, gpu or gpu_info() or {})
    skip: list[str] = []
    while True:
        inst = install_vllm(gpu or gpu_info() or {}, skip=tuple(skip))
        server = VLLMServer(model_path, profile, inst, max_context)
        try:
            return server.start()
        except BackendError as exc:
            skip.append(inst["vllm"])
            print(f"vLLM {inst['vllm']} could not serve the model; trying the next pinned version.\n{str(exc)[-1500:]}")
            if len(skip) == len(VLLM_CANDIDATES):
                raise


def _start_nf4(model_path: str, profile: dict, max_context: int, gpu: dict):
    """T4: vLLM with NF4 weights. Triton attention needs no compiler; FlashInfer is the second choice; then Transformers."""
    errors = []
    try:
        inst = install_vllm(gpu, nf4=True)
        for attention in ("TRITON_ATTN", "FLASHINFER"):
            try:
                return VLLMServer(model_path, profile, inst, max_context, attention=attention).start()
            except BackendError as exc:
                errors.append(f"vLLM with {attention}: {str(exc)[-1500:]}")
                print(errors[-1])
    except BackendError as exc:
        errors.append(str(exc)[-1500:])
        print(errors[-1])
    print("vLLM is not usable on this GPU; continuing with the slower Transformers backend.")
    fb = profile.get("fallback")
    if not fb:
        raise BackendError("\n".join(errors))
    return start_backend({**fb, "vllm_errors": errors}, max_context, model_path, gpu)
