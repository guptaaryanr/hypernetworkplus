"""Additive constructor for separate Gate 1R model locks; inherits frozen solver execution."""
import json
import time
from pathlib import Path
from ..solver import Solver, configure, torch, AutoTokenizer, AutoModelForCausalLM


class ScientificSolver(Solver):
    def __init__(self, alias, lock_path):
        self.alias = alias
        self.spec = json.loads(Path(lock_path).read_text())[alias]
        self.device, self.dtype, self.threads = "cuda", "bfloat16", 4
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Gate 1R calibration requires CUDA with BF16 support")
        configure(self.threads)
        start = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(**self._hf_args(), trust_remote_code=False)
        if not self.tokenizer.chat_template:
            raise RuntimeError("Native chat template unavailable; record before changing protocol")
        self.model = AutoModelForCausalLM.from_pretrained(
            **self._hf_args(), trust_remote_code=False, use_safetensors=True,
            torch_dtype=torch.bfloat16, attn_implementation="eager",
            low_cpu_mem_usage=True, device_map={"": self.device}).eval()
        self.model.requires_grad_(False)
        self.sync()
        self.load_seconds = time.perf_counter()-start
        if self.model.config.model_type not in ("qwen2", "llama"):
            raise RuntimeError(f"Unsupported architecture: {self.model.config.model_type}")
        self.layers = self.model.model.layers
        self.eos = self.model.generation_config.eos_token_id
        if self.eos is None:
            self.eos = self.tokenizer.eos_token_id
        if self.eos is None:
            raise RuntimeError("No EOS token configured")
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = self.eos[0] if isinstance(self.eos, list) else self.eos
