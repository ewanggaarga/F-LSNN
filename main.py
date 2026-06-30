"""
MAIN RUNNER — Deteksi Kantuk 5-Level dengan LSTM & FDNN
=========================================================
Jalankan semua step secara berurutan:
  1. Ekstraksi fitur → vector .npy
  2. Persiapan data 5-level
  3. Training LSTM & FDNN
  4. Evaluasi & perbandingan

Usage:
  python main.py              # Run all steps
  python main.py --skip 1     # Skip step 1 (jika vector sudah ada)
  python main.py --skip 1,2   # Skip step 1 & 2
"""

import os
import sys
import argparse
import subprocess
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.join(BASE_DIR, ".venv", "Scripts", "python.exe")

STEPS = {
    1: ("Ekstraksi Fitur → Vector", "step1_vectorize.py"),
    2: ("Persiapan Data 5-Level", "step2_prepare_5level.py"),
    3: ("Training LSTM & FDNN", "step3_train_lstm_fdnn.py"),
    4: ("Evaluasi & Perbandingan", "step4_evaluate.py"),
}


def run_step(step_num, step_name, script_name):
    """Jalankan satu step Python script."""
    script_path = os.path.join(BASE_DIR, script_name)
    if not os.path.exists(script_path):
        print(f"  ❌ File tidak ditemukan: {script_path}")
        return False

    print("\n" + "█" * 60)
    print(f"  STEP {step_num}: {step_name}")
    print("█" * 60)

    t_start = time.time()
    result = subprocess.run(
        [PYTHON, script_path],
        cwd=BASE_DIR,
        capture_output=False,
        text=True,
    )
    elapsed = time.time() - t_start

    if result.returncode == 0:
        print(f"\n  ✅ Step {step_num} selesai ({elapsed:.1f}s)")
        return True
    else:
        print(f"\n  ❌ Step {step_num} GAGAL (exit code: {result.returncode})")
        return False


def main():
    parser = argparse.ArgumentParser(description="Deteksi Kantuk 5-Level")
    parser.add_argument("--skip", type=str, default="",
                        help="Step yang dilewati, comma-separated (contoh: 1,2)")
    parser.add_argument("--only", type=str, default="",
                        help="Hanya jalankan step tertentu (contoh: 3)")
    args = parser.parse_args()

    skip_steps = set()
    if args.skip:
        skip_steps = {int(s.strip()) for s in args.skip.split(",") if s.strip().isdigit()}

    only_steps = set()
    if args.only:
        only_steps = {int(s.strip()) for s in args.only.split(",") if s.strip().isdigit()}

    print("╔" + "═" * 58 + "╗")
    print("║   DETEKSI KANTUK 5-LEVEL — LSTM & FDNN                    ║")
    print("║   Dataset: mata (Open/Closed) + mulut (yawn/no_yawn)      ║")
    print("╠" + "═" * 58 + "╣")
    print("║   Level 1: Sadar Penuh                                    ║")
    print("║   Level 2: Sedikit Mengantuk                              ║")
    print("║   Level 3: Cukup Mengantuk                                ║")
    print("║   Level 4: Sangat Mengantuk                               ║")
    print("║   Level 5: Microsleep                                     ║")
    print("╚" + "═" * 58 + "╝")

    if skip_steps:
        print(f"\n  ⏭ Skip steps: {sorted(skip_steps)}")
    if only_steps:
        print(f"\n  🎯 Only steps: {sorted(only_steps)}")

    total_start = time.time()

    for step_num in [1, 2, 3, 4]:
        if only_steps and step_num not in only_steps:
            continue
        if step_num in skip_steps:
            print(f"\n  ⏭ Step {step_num} dilewati.")
            continue

        name, script = STEPS[step_num]
        success = run_step(step_num, name, script)
        if not success:
            print(f"\n  ❌ Pipeline berhenti di Step {step_num}.")
            sys.exit(1)

    total_elapsed = time.time() - total_start
    print("\n" + "█" * 60)
    print(f"  ✅ SEMUA STEP SELESAI!  Total waktu: {total_elapsed:.1f}s")
    print("█" * 60)
    print(f"\n  Output di:")
    print(f"    vectors/   → Fitur & label (.npy)")
    print(f"    models/    → Model terlatih (.pth), plot, & report")
    print(f"\n  Jalankan evaluasi ulang: python step4_evaluate.py")


if __name__ == "__main__":
    main()
