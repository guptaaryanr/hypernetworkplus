"""Frozen HF causal LM; only plain text enters the solver. Single-device, batch one."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import hashlib
import json
import platform
import resource
import time
from pathlib import Path
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


def configure(threads):
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def add_model_args(ap):
    ap.add_argument("--model", choices=["qwen05", "qwen15", "smol17"], required=True)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    ap.add_argument("--threads", type=int, default=4)


class Solver:
    def __init__(self, alias, device="auto", dtype="auto", threads=4):
        configure(threads)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if dtype == "auto":
            dtype = "float32" if self.device == "cpu" else ("bfloat16" if torch.cuda.is_bf16_supported() else "float16")
        self.dtype = dtype
        self.alias = alias
        self.threads = threads
        self.spec = json.loads(Path("configs/backbones.lock.json").read_text())[alias]
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(**self._hf_args(), trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            **self._hf_args(), trust_remote_code=False, use_safetensors=True,
            torch_dtype=getattr(torch, dtype), attn_implementation="eager",
            low_cpu_mem_usage=True,
            device_map={"": self.device},
        ).eval()
        self.model.requires_grad_(False)
        self.sync()
        self.load_seconds = time.perf_counter() - t0
        if self.model.config.model_type not in ("qwen2", "llama"):
            raise RuntimeError(f"Unsupported architecture {self.model.config.model_type}")
        self.layers = self.model.model.layers
        self.eos = self.model.generation_config.eos_token_id
        if self.eos is None: self.eos = self.tokenizer.eos_token_id
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None: self.pad = self.eos[0] if isinstance(self.eos, list) else self.eos

    def _hf_args(self):
        return {"pretrained_model_name_or_path": self.spec["repo"], "revision": self.spec["revision"]}

    def sync(self):
        if self.device == "cuda": torch.cuda.synchronize()

    def memory(self):
        d = {"process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
        if self.device == "cuda":
            d.update(cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                     cuda_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        return d

    def metadata(self):
        template = self.tokenizer.chat_template or ""
        return {"alias": self.alias, **self.spec, "architecture": self.model.config.model_type,
                "layers": len(self.layers), "parameters": sum(p.numel() for p in self.model.parameters()),
                "torch": torch.__version__, "transformers": transformers.__version__,
                "python": platform.python_version(), "platform": platform.platform(),
                "device": self.device, "device_name": torch.cuda.get_device_name(0) if self.device == "cuda" else platform.processor(),
                "cuda_runtime": torch.version.cuda, "dtype": self.dtype, "threads": self.threads,
                "batch_size": 1, "attention": "eager", "deterministic_algorithms": True,
                "chat_template_sha256": hashlib.sha256(str(template).encode()).hexdigest(),
                "eos_token_id": self.eos, "pad_token_id": self.pad,
                "load_seconds_including_possible_download": self.load_seconds}

    def inputs(self, prompt):
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text, add_special_tokens=False, return_tensors="pt").to(self.device)

    @torch.inference_mode()
    def logits(self, prompt):
        inputs = self.inputs(prompt)
        return self.model(**inputs, use_cache=False).logits[0, -1].float().cpu()

    @torch.inference_mode()
    def generate(self, prompt, max_tokens):
        self.sync()
        if self.device == "cuda": torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        inputs = self.inputs(prompt)
        n = inputs["input_ids"].shape[-1]
        cfg = GenerationConfig(max_new_tokens=max_tokens, do_sample=False, num_beams=1,
                               eos_token_id=self.eos, pad_token_id=self.pad, use_cache=True)
        ids = self.model.generate(**inputs, generation_config=cfg)[0, n:]
        # New input and no externally supplied past_key_values for every call.
        token_ids = ids.tolist()
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        self.sync()
        elapsed = time.perf_counter() - start
        eos = self.eos if isinstance(self.eos, list) else [self.eos]
        return {"text": text, "token_ids": token_ids, "prompt_tokens": n, "generated_tokens": len(token_ids),
                "hit_token_cap": len(token_ids) == max_tokens and (not token_ids or token_ids[-1] not in eos),
                "seconds": elapsed, **self.memory()}
