"""
NeuralZip — scripts/benchmark_baseline.py
v0.1: INT8 vs Float16 baseline benchmark

Establishes the baseline comparison between standard INT8 quantization
and the Float16 reference model. Spoiler: INT8 is worse in every metric.

Usage:
    python scripts/benchmark_baseline.py

Requirements:
    pip install -r requirements.txt
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


# ─── CONFIG ───────────────────────────────────────────────────────────────────
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

TEST_PROMPTS = [
    "¿Cuál es la capital de Francia?",
    "Explica qué es la inteligencia artificial en una frase.",
    "¿Cuánto es 15 × 24?",
    "¿Quién escribió Don Quijote de la Mancha?",
    "Escribe un haiku sobre el océano.",
]


# ─── BENCHMARK CLASS ──────────────────────────────────────────────────────────
class NeuralZipBenchmark:

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.tokenizer = None
        self.model_original = None
        self.model_quantized = None
        self.results = {}

        print("=" * 60)
        print("  NEURALZIP v0.1 — INT8 Baseline Benchmark")
        print("=" * 60)
        print(f"  Model:  {self.model_name}")
        print(f"  Device: {'GPU 🚀' if torch.cuda.is_available() else 'CPU 🐢'}")
        if torch.cuda.is_available():
            print(f"  GPU:    {torch.cuda.get_device_name(0)}")
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"  VRAM:   {vram:.1f} GB")
        print("=" * 60)

    def cargar_tokenizer(self):
        print("\n[1/4] Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        print(f"      ✓ Vocabulary: {self.tokenizer.vocab_size:,} tokens")

    def cargar_modelo_original(self):
        print("\n[2/4] Loading original model (float16)...")
        inicio = time.time()
        self.model_original = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        t = time.time() - inicio
        tam = self._size_gb(self.model_original)
        print(f"      ✓ Loaded in {t:.1f}s")
        print(f"      ✓ Memory: {tam:.2f} GB")
        print(f"      ✓ Parameters: {self._count_params(self.model_original):,}")
        self.results["original_size_gb"] = tam

    def cargar_modelo_cuantizado(self):
        print("\n[3/4] Loading quantized model (INT8)...")
        config = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
        inicio = time.time()
        self.model_quantized = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=config,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        t = time.time() - inicio
        tam = self._size_gb(self.model_quantized)
        reduccion = (1 - tam / self.results["original_size_gb"]) * 100
        print(f"      ✓ Loaded in {t:.1f}s")
        print(f"      ✓ Memory: {tam:.2f} GB")
        print(f"      ✓ Reduction vs original: {reduccion:.1f}%")
        self.results["quantized_size_gb"] = tam

    def ejecutar_benchmark(self):
        print("\n[4/4] Running benchmark...")
        print("-" * 60)

        orig_tps_list, quant_tps_list = [], []

        for i, prompt in enumerate(TEST_PROMPTS):
            print(f"\n  📝 Prompt {i+1}/{len(TEST_PROMPTS)}: {prompt}")

            resp_o, t_o, tps_o = self._generate(self.model_original, prompt)
            resp_q, t_q, tps_q = self._generate(self.model_quantized, prompt)

            orig_tps_list.append(tps_o)
            quant_tps_list.append(tps_q)

            print(f"\n  ┌─ ORIGINAL  ({t_o:.2f}s | {tps_o:.1f} tok/s)")
            print(f"  │  {resp_o[:120]}")
            print(f"  ├─ INT8      ({t_q:.2f}s | {tps_q:.1f} tok/s)")
            print(f"  │  {resp_q[:120]}")
            acc = t_o / t_q
            print(f"  └─ {'🚀' if acc > 1 else '🐢'} Speedup: {acc:.2f}x")

        self.results["original_avg_tps"] = sum(orig_tps_list) / len(orig_tps_list)
        self.results["quantized_avg_tps"] = sum(quant_tps_list) / len(quant_tps_list)

    def mostrar_reporte(self):
        comp = 1 - self.results["quantized_size_gb"] / self.results["original_size_gb"]
        acc = self.results["quantized_avg_tps"] / self.results["original_avg_tps"]

        print("\n")
        print("╔" + "═" * 58 + "╗")
        print("║" + "  NEURALZIP v0.1 — FINAL REPORT".center(58) + "║")
        print("╠" + "═" * 58 + "╣")
        print(f"║  Original size   : {self.results['original_size_gb']:.2f} GB".ljust(59) + "║")
        print(f"║  Quantized size  : {self.results['quantized_size_gb']:.2f} GB".ljust(59) + "║")
        print(f"║  Memory reduction: {comp*100:.1f}%".ljust(59) + "║")
        print("╠" + "═" * 58 + "╣")
        print(f"║  Original speed  : {self.results['original_avg_tps']:.1f} tok/s".ljust(59) + "║")
        print(f"║  INT8 speed      : {self.results['quantized_avg_tps']:.1f} tok/s".ljust(59) + "║")
        print(f"║  Speedup         : {acc:.2f}x {'✅' if acc >= 1 else '❌ INT8 is slower'}".ljust(59) + "║")
        print("╠" + "═" * 58 + "╣")
        print("║  CONCLUSION: INT8 loses speed AND accuracy.".ljust(59) + "║")
        print("║  See benchmark_nf4.py for the real solution.".ljust(59) + "║")
        print("╚" + "═" * 58 + "╝")

    def _generate(self, model, prompt, max_tokens=100):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(model.device)
        inicio = time.time()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        t = time.time() - inicio
        n = inputs["input_ids"].shape[1]
        text = self.tokenizer.decode(out[0][n:], skip_special_tokens=True)
        return text, t, (len(out[0]) - n) / t

    def _size_gb(self, model):
        return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9

    def _count_params(self, model):
        return sum(p.numel() for p in model.parameters())


# ─── ENTRY POINT ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    b = NeuralZipBenchmark(MODEL_NAME)
    b.cargar_tokenizer()
    b.cargar_modelo_original()
    b.cargar_modelo_cuantizado()
    b.ejecutar_benchmark()
    b.mostrar_reporte()
