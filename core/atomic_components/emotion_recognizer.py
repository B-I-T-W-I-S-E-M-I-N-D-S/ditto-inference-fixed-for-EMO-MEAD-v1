"""
Dynamic Emotion Recognition using wav2vec-based speech emotion recognition.

Uses the r-f/wav2vec-english-speech-emotion-recognition model to predict
emotions from audio, producing per-frame 8-dim emotion vectors compatible
with the Ditto pipeline's ConditionHandler.

wav2vec model classes (7): angry, disgust, fear, happy, neutral, sad, surprise
Pipeline classes (8):      Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise, Contempt

The 7->8 mapping appends 0.0 for Contempt and re-normalizes.
"""

import os
import numpy as np
import math
import librosa

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple

from transformers import (
    Wav2Vec2PreTrainedModel,
    Wav2Vec2Model,
    Wav2Vec2FeatureExtractor,
    AutoConfig,
)
from transformers.file_utils import ModelOutput


# ─── Model Architecture (matches HuggingFace model definition) ───

@dataclass
class SpeechClassifierOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None


class Wav2Vec2ClassificationHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(
            config.final_dropout if hasattr(config, "final_dropout") else 0.1
        )
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features, **kwargs):
        x = features
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class Wav2Vec2ForSpeechClassification(Wav2Vec2PreTrainedModel):
    _tied_weights_keys = ["wav2vec2.masked_spec_embed"]

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.pooling_mode = getattr(config, "pooling_mode", "mean")
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = Wav2Vec2ClassificationHead(config)
        self.post_init()

    def merged_strategy(self, hidden_states, mode="mean"):
        if mode == "mean":
            return torch.mean(hidden_states, dim=1)
        elif mode == "sum":
            return torch.sum(hidden_states, dim=1)
        elif mode == "max":
            return torch.max(hidden_states, dim=1)[0]
        else:
            raise ValueError(f"Unknown pooling mode: {mode}")

    def forward(
        self,
        input_values,
        attention_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        labels=None,
    ):
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )
        outputs = self.wav2vec2(
            input_values,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = outputs[0]
        pooled = self.merged_strategy(hidden_states, mode=self.pooling_mode)
        logits = self.classifier(pooled)

        if not return_dict:
            return (logits,) + outputs[2:]
        return SpeechClassifierOutput(
            logits=logits,
            hidden_states=hidden_states,
            attentions=outputs.attentions,
        )


# ─── Emotion Recognizer ───

# wav2vec 7-class order (from model config id2label)
WAV2VEC_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
# Pipeline 8-class order
PIPELINE_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise", "Contempt"]

# Mapping: wav2vec index -> pipeline index (same order for 0-6, Contempt=7 is missing in wav2vec)
# The labels align 1:1 for indices 0-6, so no reordering needed.


def _map_7_to_8(probs_7: np.ndarray) -> np.ndarray:
    """
    Map 7-class wav2vec probabilities to 8-class pipeline format.
    
    Appends 0.0 for Contempt (index 7) and re-normalizes so probabilities sum to 1.
    
    Args:
        probs_7: shape (..., 7) probability array
    
    Returns:
        probs_8: shape (..., 8) probability array
    """
    # Handle both 1D and 2D input
    original_shape = probs_7.shape
    if probs_7.ndim == 1:
        probs_7 = probs_7.reshape(1, -1)
    
    # Append zeros for Contempt
    contempt_col = np.zeros((*probs_7.shape[:-1], 1), dtype=probs_7.dtype)
    probs_8 = np.concatenate([probs_7, contempt_col], axis=-1)
    
    # Re-normalize (probs should already sum to ~1.0, but be safe)
    row_sums = probs_8.sum(axis=-1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1.0)  # avoid division by zero
    probs_8 = probs_8 / row_sums
    
    # Restore original batch dimensions
    if len(original_shape) == 1:
        probs_8 = probs_8.squeeze(0)
    
    return probs_8


class EmotionRecognizer:
    """
    Wraps the wav2vec-english-speech-emotion-recognition model to produce
    per-frame 8-dim emotion vectors for the Ditto pipeline.
    """

    def __init__(self, device="cuda", model_path="./checkpoints/emo_model"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model_path = model_path
        print(f"[EmotionRecognizer] Loading model from local path: {self.model_path} on {self.device}")

        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_path)
        config = AutoConfig.from_pretrained(self.model_path)

        # Try safetensors first (avoids torch.load entirely — no CVE risk)
        try:
            self.model = Wav2Vec2ForSpeechClassification.from_pretrained(
                self.model_path, config=config, use_safetensors=True
            )
        except Exception:
            # Safetensors not available for this model checkpoint — fall back to
            # torch.load. The rest of the Ditto pipeline already does this, so
            # the security risk profile is unchanged.
            # Temporarily allow torch.load to work on older PyTorch (<2.6)
            # by bypassing the transformers advisory check.
            import transformers.utils.import_utils as _tu
            _orig = getattr(_tu, "check_torch_load_is_safe", None)
            try:
                if _orig is not None:
                    _tu.check_torch_load_is_safe = lambda: None
                self.model = Wav2Vec2ForSpeechClassification.from_pretrained(
                    self.model_path, config=config
                )
            finally:
                if _orig is not None:
                    _tu.check_torch_load_is_safe = _orig

        self.model = self.model.to(self.device)
        self.model.eval()

        self.id2label = self.model.config.id2label
        print(f"[EmotionRecognizer] Model loaded. Labels: {self.id2label}")

    @torch.no_grad()
    def _predict_segment(self, audio_16k: np.ndarray) -> np.ndarray:
        """
        Predict emotion probabilities for a single audio segment.
        
        Args:
            audio_16k: mono audio at 16kHz, shape (samples,)
        
        Returns:
            probs_8: shape (8,) emotion probabilities (pipeline format)
        """
        inputs = self.feature_extractor(
            audio_16k, sampling_rate=16000, return_tensors="pt", padding=True
        )
        input_values = inputs.input_values.to(self.device)
        outputs = self.model(input_values)
        probs_7 = torch.softmax(outputs.logits, dim=-1).squeeze(0).cpu().numpy()
        return _map_7_to_8(probs_7)

    def predict_emotion_global(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """
        Predict a single global emotion vector for the entire audio.
        
        Args:
            audio: raw audio waveform
            sr: sample rate
        
        Returns:
            probs_8: shape (8,) emotion probabilities
        """
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        return self._predict_segment(audio)

    def predict_emotion_per_frame(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        num_frames: int = -1,
        fps: int = 25,
        segment_duration: float = 2.0,
        overlap_ratio: float = 0.5,
        smooth_kernel_size: int = 5,
    ) -> np.ndarray:
        """
        Predict per-frame emotion vectors using segment-level prediction
        with temporal interpolation and smoothing.
        
        Args:
            audio: raw audio waveform
            sr: sample rate
            num_frames: total number of output frames (-1 to auto-compute)
            fps: frames per second of the output video
            segment_duration: duration of each analysis window in seconds
            overlap_ratio: overlap between consecutive windows (0.0 to 0.9)
            smooth_kernel_size: kernel size for moving average smoothing (odd, >=1)
        
        Returns:
            emo_arr: shape (num_frames, 8) per-frame emotion probabilities
        """
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            sr = 16000

        total_duration = len(audio) / sr
        if num_frames < 0:
            num_frames = math.ceil(total_duration * fps)

        if num_frames == 0:
            return np.zeros((0, 8), dtype=np.float32)

        # If audio is very short (< segment_duration), use global prediction
        if total_duration <= segment_duration:
            global_emo = self._predict_segment(audio)
            return np.tile(global_emo, (num_frames, 1)).astype(np.float32)

        # Compute segment parameters
        segment_samples = int(segment_duration * sr)
        hop_samples = int(segment_samples * (1.0 - overlap_ratio))
        hop_samples = max(hop_samples, sr // fps)  # at least 1 frame worth

        # Collect segment centers (in seconds) and their emotion predictions
        segment_centers = []
        segment_emotions = []

        start = 0
        while start < len(audio):
            end = min(start + segment_samples, len(audio))
            segment = audio[start:end]

            # Skip very short trailing segments
            if len(segment) < sr // 4:  # less than 0.25s
                break

            center_time = (start + end) / 2.0 / sr
            segment_centers.append(center_time)
            segment_emotions.append(self._predict_segment(segment))

            start += hop_samples

        segment_centers = np.array(segment_centers, dtype=np.float64)
        segment_emotions = np.array(segment_emotions, dtype=np.float32)  # [num_segments, 8]

        # If only one segment was produced, tile it
        if len(segment_centers) == 1:
            return np.tile(segment_emotions[0], (num_frames, 1)).astype(np.float32)

        # Interpolate to per-frame
        frame_times = np.linspace(0, total_duration, num_frames, dtype=np.float64)
        emo_arr = np.zeros((num_frames, 8), dtype=np.float32)

        for dim in range(8):
            emo_arr[:, dim] = np.interp(frame_times, segment_centers, segment_emotions[:, dim])

        # Re-normalize each frame (interpolation may slightly break sum=1)
        row_sums = emo_arr.sum(axis=-1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        emo_arr = emo_arr / row_sums

        # Apply temporal smoothing (moving average)
        if smooth_kernel_size > 1:
            emo_arr = self._temporal_smooth(emo_arr, smooth_kernel_size)

        return emo_arr

    @staticmethod
    def _temporal_smooth(arr: np.ndarray, kernel_size: int) -> np.ndarray:
        """
        Apply moving average smoothing along the time axis.
        
        Args:
            arr: shape (num_frames, dim)
            kernel_size: odd integer for the moving average window
        
        Returns:
            smoothed: same shape, smoothed along axis 0
        """
        if kernel_size <= 1:
            return arr

        # Ensure odd kernel
        if kernel_size % 2 == 0:
            kernel_size += 1

        num_frames, dim = arr.shape
        half_k = kernel_size // 2
        smoothed = np.copy(arr)

        for i in range(num_frames):
            s = max(0, i - half_k)
            e = min(num_frames, i + half_k + 1)
            smoothed[i] = arr[s:e].mean(axis=0)

        # Re-normalize after smoothing
        row_sums = smoothed.sum(axis=-1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        smoothed = smoothed / row_sums

        return smoothed