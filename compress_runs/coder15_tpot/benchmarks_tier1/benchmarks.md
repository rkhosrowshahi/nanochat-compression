# Qwen/Qwen2.5-Coder-1.5B-Instruct: benchmarks of the Pareto front (compress_runs/coder15_tpot, archive50)

| Configuration | KLD (nats) | TPOT (ms/tok) | Memory (GiB) | Bits/weight | HumanEval+ pass@1 (0-shot) | MBPP+ pass@1 (3-shot) | MMLU accuracy (5-shot) | GSM8K accuracy (5-shot) | ARC-Challenge accuracy (0-shot) | Average | Retained (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| uncompressed (bfloat16) | 0.0000 | 6.17 (1.00x) | 2.88 (1.00x) | 16.00 | 44.5 | 65.6 | 49.5 | 49.0 | 41.2 | 50.0 | 100.0 |
| qkv:BBBBBBBBBBBBBBBBBBBBBBBBBBBB o:BBBBBBB3BBBBBBBBBBBBBBBBBBBB up:BBBB3BBBBBBBBBBBBBBBBBBBBBBB down:BBBBB8BBBBBBBBBBBBBBBBBBBBBB head:B | 0.0006 | 6.13 (1.01x) | 2.82 (1.02x) | 15.68 | 46.3 | 65.6 | 49.4 | 49.4 | 40.8 | 50.3 | 100.7 |
| qkv:BBBB33BB6BBBBBBBBBBBBBBBBBBB o:B3BBBBBB3BBBBBBBBBBBBBBBBBBB up:B3B3383333BBBBBB3BBBBBBBBBBB down:BBB6B86B333BB6BBBBB3BBBBBBBB head:B | 0.0025 | 5.84 (1.06x) | 2.39 (1.20x) | 13.31 | 43.9 | 67.7 | 48.9 | 47.5 | 40.5 | 49.7 | 99.5 |
| qkv:BB6B33B3BBBBBB3BBBBBBB333B3B o:33BBBB6B3BBB3BBBBBBBBBBBBBBB up:3B33333633B3BBB6B3BB3BB3BBBB down:8BB6B6BB333B36BB3B333BBB83BB head:B | 0.0045 | 5.59 (1.10x) | 2.08 (1.39x) | 11.55 | 45.1 | 65.6 | 48.7 | 47.9 | 41.0 | 49.7 | 99.4 |
| qkv:8B33B3BB6BB3BBBBBBBBBB333B3B o:3B38BB3BBBBB33BBBB3B333B336B up:6333333333333BB33BB33BB33B8B down:83B833633833338BBB3B63B333BB head:B | 0.0070 | 5.34 (1.15x) | 1.73 (1.66x) | 9.61 | 45.7 | 66.1 | 48.4 | 46.1 | 40.1 | 49.3 | 98.7 |
| qkv:BB38B33363866383BB33BB3B38BB o:33388B3B8B333BB83B3BB68BB38B up:3333386333B3333333B33333333B down:3BB6B833333B383B3336333333B3 head:B | 0.0099 | 5.13 (1.20x) | 1.47 (1.95x) | 8.19 | 47.0 | 65.1 | 49.3 | 45.5 | 39.2 | 49.2 | 98.5 |
| qkv:6338B33833833B833363838B3833 o:B33668833B3338333B3B3333B333 up:8333386836338333333633383333 down:336836383B3838333333333836B6 head:B | 0.0139 | 4.93 (1.25x) | 1.23 (2.34x) | 6.85 | 45.7 | 64.6 | 48.2 | 44.8 | 39.3 | 48.5 | 97.1 |
| qkv:6338333336363386338386B333B3 o:6333836333336633333363636636 up:6636363636368633338663336383 down:3633363363363886633363333636 head:3 | 0.0198 | 4.74 (1.30x) | 1.30 (2.21x) | 4.83 | 41.5 | 61.6 | 47.4 | 44.7 | 39.2 | 46.9 | 93.8 |
| qkv:636836666883B686686638688836 o:88368866866636683636666B6686 up:6688886666836638666886868688 down:8363666863686688686883868666 head:3 | 0.0228 | 4.71 (1.31x) | 1.26 (2.29x) | 4.58 | 41.5 | 64.6 | 45.4 | 44.5 | 39.9 | 47.2 | 94.4 |
| qkv:8888888888888888888888888888 o:8888888888888888888888888888 up:8888888888888888888888888888 down:8888888888888888888888888888 head:B | 0.0241 | 4.80 (1.29x) | 1.08 (2.65x) | 6.03 | 43.9 | 63.8 | 47.0 | 43.8 | 40.9 | 47.9 | 95.8 |
| qkv:8888888888888888888888888888 o:8888888888888888888888888888 up:8888888888888888888888888888 down:8888888888888888888888888888 head:8 | 0.0288 | 4.66 (1.32x) | 1.20 (2.40x) | 4.25 | 47.0 | 64.3 | 47.1 | 45.7 | 40.4 | 48.9 | 97.9 |

pass@1 (code) or accuracy (multiple choice, GSM8K), in percent; greedy decoding. Retained: the average as a percentage of the uncompressed model's. KLD: mean KL divergence from the uncompressed model on the search's code calibration windows. TPOT: time per output token from the run's latency table (NVIDIA A100 80GB PCIe), with the speedup; memory: the model as loaded on the GPU (no KV cache), with the compression ratio.
Standard errors of the uncompressed model: HumanEval+ ±3.9; MBPP+ ±2.4; MMLU ±0.4; GSM8K ±1.4; ARC-Challenge ±1.4.
