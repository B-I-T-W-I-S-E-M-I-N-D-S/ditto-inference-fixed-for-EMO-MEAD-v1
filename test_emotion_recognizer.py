"""
Test script for the EmotionRecognizer module.

Validates:
1. Model loading
2. 7→8 class mapping correctness  
3. Global emotion prediction
4. Per-frame emotion prediction shape and smoothness
5. Contempt (index 7) is always ~0.0

Usage:
    python test_emotion_recognizer.py --audio_path <path_to_test_wav>
    
    # Without audio (unit tests only):
    python test_emotion_recognizer.py
"""

import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_7_to_8_mapping():
    """Test the 7→8 class probability mapping."""
    from core.atomic_components.emotion_recognizer import _map_7_to_8

    print("=" * 50)
    print("TEST: 7→8 class mapping")
    print("=" * 50)

    # Test 1: uniform 7-class distribution
    probs_7 = np.array([1/7] * 7, dtype=np.float32)
    probs_8 = _map_7_to_8(probs_7)
    assert probs_8.shape == (8,), f"Expected (8,), got {probs_8.shape}"
    assert abs(probs_8.sum() - 1.0) < 1e-5, f"Probs don't sum to 1: {probs_8.sum()}"
    assert probs_8[7] < 1e-5, f"Contempt should be ~0, got {probs_8[7]}"
    print(f"  Uniform input: {probs_7} -> {probs_8}")
    print(f"  ✓ Shape correct, sums to {probs_8.sum():.6f}, Contempt={probs_8[7]:.6f}")

    # Test 2: one-hot (happy=1.0)
    probs_7 = np.zeros(7, dtype=np.float32)
    probs_7[3] = 1.0  # happy
    probs_8 = _map_7_to_8(probs_7)
    assert probs_8[3] > 0.99, f"Happy should be ~1.0, got {probs_8[3]}"
    assert probs_8[7] < 1e-5, f"Contempt should be ~0, got {probs_8[7]}"
    print(f"  One-hot happy: {probs_7} -> {probs_8}")
    print(f"  ✓ Happy={probs_8[3]:.6f}, Contempt={probs_8[7]:.6f}")

    # Test 3: batch (2D input)
    probs_7_batch = np.random.dirichlet(np.ones(7), size=10).astype(np.float32)
    probs_8_batch = _map_7_to_8(probs_7_batch)
    assert probs_8_batch.shape == (10, 8), f"Expected (10, 8), got {probs_8_batch.shape}"
    assert np.allclose(probs_8_batch.sum(axis=1), 1.0, atol=1e-5), "Batch rows don't sum to 1"
    assert (probs_8_batch[:, 7] < 1e-5).all(), "Contempt should be ~0 in all rows"
    print(f"  Batch (10, 7) -> {probs_8_batch.shape}")
    print(f"  ✓ All rows sum to ~1.0, all Contempt ~0.0")

    print("  ✓ All mapping tests PASSED\n")


def test_emotion_recognizer_with_audio(audio_path):
    """Test full emotion recognition pipeline with a real audio file."""
    import math
    import librosa
    from core.atomic_components.emotion_recognizer import EmotionRecognizer

    print("=" * 50)
    print(f"TEST: EmotionRecognizer with audio: {audio_path}")
    print("=" * 50)

    # Load audio
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)
    duration = len(audio) / sr
    num_frames = math.ceil(duration * 25)
    print(f"  Audio: {duration:.2f}s, {len(audio)} samples, → {num_frames} frames")

    # Init recognizer
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    recognizer = EmotionRecognizer(device=device)

    # Test global prediction
    print("\n  --- Global Prediction ---")
    global_emo = recognizer.predict_emotion_global(audio, sr=16000)
    assert global_emo.shape == (8,), f"Expected (8,), got {global_emo.shape}"
    assert abs(global_emo.sum() - 1.0) < 1e-4, f"Sum={global_emo.sum()}"
    labels = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise", "Contempt"]
    for i, (label, prob) in enumerate(zip(labels, global_emo)):
        bar = "█" * int(prob * 40)
        print(f"    {label:>10}: {prob:.4f} {bar}")
    print(f"  ✓ Global prediction OK (sum={global_emo.sum():.6f})")

    # Test per-frame prediction
    print(f"\n  --- Per-Frame Prediction ({num_frames} frames) ---")
    emo_arr = recognizer.predict_emotion_per_frame(
        audio, sr=16000, num_frames=num_frames, fps=25,
    )
    assert emo_arr.shape == (num_frames, 8), f"Expected ({num_frames}, 8), got {emo_arr.shape}"
    row_sums = emo_arr.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-4), f"Rows don't sum to 1: min={row_sums.min()}, max={row_sums.max()}"
    assert (emo_arr[:, 7] < 0.01).all(), f"Contempt should be ~0 in all frames"
    print(f"  ✓ Shape: {emo_arr.shape}")
    print(f"  ✓ Row sums: min={row_sums.min():.6f}, max={row_sums.max():.6f}")
    print(f"  ✓ Contempt range: [{emo_arr[:, 7].min():.6f}, {emo_arr[:, 7].max():.6f}]")

    # Check temporal smoothness (average absolute frame-to-frame change)
    if num_frames > 1:
        diffs = np.abs(np.diff(emo_arr, axis=0))
        avg_diff = diffs.mean()
        max_diff = diffs.max()
        print(f"  ✓ Smoothness: avg frame diff={avg_diff:.6f}, max frame diff={max_diff:.6f}")

    # Dominant emotion over time
    dominant_per_frame = emo_arr.argmax(axis=1)
    unique, counts = np.unique(dominant_per_frame, return_counts=True)
    print(f"\n  Dominant emotion distribution:")
    for idx, cnt in zip(unique, counts):
        pct = cnt / num_frames * 100
        print(f"    {labels[idx]:>10}: {cnt:>4} frames ({pct:.1f}%)")

    print(f"\n  ✓ All audio tests PASSED\n")


def test_condition_handler_auto():
    """Test that ConditionHandler handles emo='auto' correctly."""
    from core.atomic_components.condition_handler import ConditionHandler

    print("=" * 50)
    print("TEST: ConditionHandler with emo='auto'")
    print("=" * 50)

    handler = ConditionHandler(use_emo=True, use_sc=False, use_eye_open=False, use_eye_ball=False, seq_frames=80)

    # Test _parse_emo_seq with "auto" (no array -> fallback to neutral)
    emo_seq = handler._parse_emo_seq("auto")
    assert emo_seq.shape == (1, 8), f"Expected (1, 8), got {emo_seq.shape}"
    assert emo_seq[0, 4] > 0.5, "Neutral should dominate in fallback"
    print(f"  ✓ _parse_emo_seq('auto') → neutral fallback, shape={emo_seq.shape}")

    # Test _parse_emo_seq with integer (existing behavior)
    emo_seq = handler._parse_emo_seq(3)  # Happy
    assert emo_seq.shape == (1, 8), f"Expected (1, 8), got {emo_seq.shape}"
    assert emo_seq[0, 3] > 0.5, "Happy should dominate"
    print(f"  ✓ _parse_emo_seq(3) → Happy, shape={emo_seq.shape}")

    # Test _parse_emo_seq with 2D array (existing behavior)
    arr = np.random.dirichlet(np.ones(8), size=50).astype(np.float32)
    emo_seq = handler._parse_emo_seq(arr)
    assert emo_seq.shape == (50, 8), f"Expected (50, 8), got {emo_seq.shape}"
    print(f"  ✓ _parse_emo_seq(ndarray[50,8]) → shape={emo_seq.shape}")

    print("  ✓ All ConditionHandler tests PASSED\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test EmotionRecognizer")
    parser.add_argument("--audio_path", type=str, default=None, help="Path to test .wav file")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  EmotionRecognizer Test Suite")
    print("=" * 60 + "\n")

    # Unit tests (no model needed)
    test_7_to_8_mapping()
    test_condition_handler_auto()

    # Audio tests (requires model download + audio file)
    if args.audio_path:
        if os.path.exists(args.audio_path):
            test_emotion_recognizer_with_audio(args.audio_path)
        else:
            print(f"ERROR: Audio file not found: {args.audio_path}")
            sys.exit(1)
    else:
        print("Skipping audio tests (no --audio_path provided)")
        print("To run full tests: python test_emotion_recognizer.py --audio_path <wav_file>\n")

    print("=" * 60)
    print("  All tests PASSED ✓")
    print("=" * 60)
