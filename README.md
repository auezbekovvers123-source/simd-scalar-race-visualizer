# SIMD vs Scalar Race Visualizer

Interactive Windows desktop demo that compares **scalar** (one element at a time) vs **SIMD-style** parallel processing (4-wide SSE or 8-wide AVX) with an animated race, live metrics, NumPy benchmarks, and an educational panel.

## Features

- Side-by-side animation: scalar lane vs SIMD lane (grids + racetrack with cars)
- Countdown, step mode, optional race sounds
- Live cycle counters, cycles-saved meter, pseudocode highlighting
- Real NumPy timing: Python loop vs vectorized operations
- Bar chart, speedup badge, CSV export, screenshot, CPU architecture diagram

## Requirements

- Windows 10/11
- Python 3.10+

## Install & run

```bash
pip install -r requirements.txt
python simd_scalar_race_visualizer.py
```

## Controls

| Control | Options |
|---------|---------|
| Array size | 1K / 10K / 100K |
| Operation | Vector Add, Dot Product, Array Multiply |
| SIMD width | SSE (4-wide) / AVX (8-wide) |

Click **Run Race** to start. Use **Step mode** to advance one tick at a time.

## License

MIT — use freely for teaching and demos.
