# Benchmark Results — Tesla T4 (Google Colab)

## Hardware
- GPU: Tesla T4
- VRAM: 15.6 GB
- Platform: Google Colab

## Model
- Qwen/Qwen2.5-0.5B-Instruct
- 494,032,768 parameters

---

## v0.2 Results — NF4 vs INT8 vs Float16

| Method | Memory | Speed (avg) | Notes |
|--------|--------|-------------|-------|
| Float16 (baseline) | 0.99 GB | 13.8 tok/s | Reference |
| INT8 (bitsandbytes) | 0.63 GB | 6.7 tok/s | 2x slower than baseline |
| **NF4 + DoubleQuant** | **0.45 GB** | **12.4 tok/s** | Best ratio |

**Memory reduction (NF4 vs baseline): 54.3%**  
**Speed retention: 89.9% of baseline**

---

## Accuracy Test — "Who wrote Don Quixote?"

```
Float16:  Miguel de Cervantes Saavedra  ✅ CORRECT
INT8:     Miguel de Cervantes y Góngora  ❌ HALLUCINATION
NF4:      Miguel de Cervantes Saavedra  ✅ CORRECT
```

**INT8 introduces factual errors. NF4 does not.**

---

## v0.1 Results — INT8 vs Float16 (CPU + GPU)

### CPU (Windows local machine)
| Method | Memory | Speed |
|--------|--------|-------|
| Float16 | 0.92 GB | 6.3 tok/s |
| INT8 | 0.59 GB | 0.8 tok/s |

*Note: INT8 is even more inefficient on CPU — not designed for CPU inference.*

### GPU (Tesla T4)
| Method | Memory | Speed |
|--------|--------|-------|
| Float16 | 0.92 GB | 25.0 tok/s |
| INT8 | 0.59 GB | 6.1 tok/s |

*INT8 is 4x slower on GPU too.*

---

## Conclusion

NF4 (Normal Float 4-bit) outperforms INT8 in every metric:
- Less memory (0.45 GB vs 0.63 GB)
- More accurate (no hallucinations)
- Faster (12.4 vs 6.7 tok/s)

The reason: NF4 places quantization bins according to the normal distribution of model weights, which is statistically optimal. INT8 uses uniform bins, which wastes precision on rarely-occurring values.

---

*Next: per-layer adaptive thresholds to beat NF4 standard (v0.3)*
