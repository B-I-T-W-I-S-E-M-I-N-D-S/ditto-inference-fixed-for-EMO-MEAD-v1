import librosa
import math
import os
import numpy as np
import random
import torch
import pickle

from stream_pipeline_online import StreamSDK


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["PL_GLOBAL_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_pkl(pkl):
    with open(pkl, "rb") as f:
        return pickle.load(f)


def run(SDK: StreamSDK, audio_path: str, source_path: str, output_path: str, more_kwargs: str | dict = {}):

    if isinstance(more_kwargs, str):
        more_kwargs = load_pkl(more_kwargs)
    setup_kwargs = more_kwargs.get("setup_kwargs", {})
    run_kwargs = more_kwargs.get("run_kwargs", {})

    # ======== Dynamic Emotion Recognition ========
    emo = setup_kwargs.get("emo", SDK.default_kwargs.get("emo", 4))
    if isinstance(emo, str) and emo.lower() == "auto":
        print("[inference] emo='auto' detected — running dynamic emotion recognition...")
        audio, sr = librosa.core.load(audio_path, sr=16000)
        num_f = math.ceil(len(audio) / 16000 * 25)

        # Lazy-load emotion recognizer
        if SDK.emotion_recognizer is None:
            from core.atomic_components.emotion_recognizer import EmotionRecognizer
            device = "cuda" if torch.cuda.is_available() else "cpu"
            emo_model_path = setup_kwargs.get("emo_model_path", "./checkpoints/emo_model")
            SDK.emotion_recognizer = EmotionRecognizer(device=device, model_path=emo_model_path)

        # Predict per-frame emotion from audio
        emo_arr = SDK.emotion_recognizer.predict_emotion_per_frame(
            audio, sr=16000, num_frames=num_f, fps=25,
        )
        print(f"[inference] Emotion array shape: {emo_arr.shape}")

        # Log dominant emotions for debugging
        avg_emo = emo_arr.mean(axis=0)
        labels = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise", "Contempt"]
        top3 = sorted(enumerate(avg_emo), key=lambda x: -x[1])[:3]
        print(f"[inference] Avg emotions: {', '.join(f'{labels[i]}={v:.3f}' for i, v in top3)}")

        # Store on SDK for condition_handler.setup() to pick up
        SDK._emo_arr = emo_arr
        setup_kwargs["emo"] = "auto"
    else:
        audio, sr = None, None

    SDK.setup(source_path, output_path, **setup_kwargs)

    # Load audio if not loaded yet (non-auto path)
    if audio is None:
        audio, sr = librosa.core.load(audio_path, sr=16000)
    num_f = math.ceil(len(audio) / 16000 * 25)

    fade_in = run_kwargs.get("fade_in", -1)
    fade_out = run_kwargs.get("fade_out", -1)
    ctrl_info = run_kwargs.get("ctrl_info", {})
    SDK.setup_Nd(N_d=num_f, fade_in=fade_in, fade_out=fade_out, ctrl_info=ctrl_info)

    online_mode = SDK.online_mode
    if online_mode:
        chunksize = run_kwargs.get("chunksize", (3, 5, 2))
        audio = np.concatenate([np.zeros((chunksize[0] * 640,), dtype=np.float32), audio], 0)
        split_len = int(sum(chunksize) * 0.04 * 16000) + 80  # 6480
        for i in range(0, len(audio), chunksize[1] * 640):
            audio_chunk = audio[i:i + split_len]
            if len(audio_chunk) < split_len:
                audio_chunk = np.pad(audio_chunk, (0, split_len - len(audio_chunk)), mode="constant")
            SDK.run_chunk(audio_chunk, chunksize)
    else:
        aud_feat = SDK.wav2feat.wav2feat(audio)
        SDK.audio2motion_queue.put(aud_feat)
    SDK.close()

    cmd = f'ffmpeg -loglevel error -y -i "{SDK.tmp_output_path}" -i "{audio_path}" -map 0:v -map 1:a -c:v copy -c:a aac "{output_path}"'
    print(cmd)
    os.system(cmd)

    print(output_path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="./checkpoints/ditto_trt_Ampere_Plus", help="path to trt data_root")
    parser.add_argument("--cfg_pkl", type=str, default="./checkpoints/ditto_cfg/v0.4_hubert_cfg_trt.pkl", help="path to cfg_pkl")

    parser.add_argument("--audio_path", type=str, help="path to input wav")
    parser.add_argument("--source_path", type=str, help="path to input image")
    parser.add_argument("--output_path", type=str, help="path to output mp4")
    parser.add_argument("--emo", type=str, default="4",
                        help="Emotion: integer label (0-7), or 'auto' for dynamic emotion recognition from audio")
    parser.add_argument("--emo_model_path", type=str, default="./checkpoints/emo_model",
                        help="Path to the local directory containing the wav2vec emotion model")
    args = parser.parse_args()

    # init sdk
    data_root = args.data_root   # model dir
    cfg_pkl = args.cfg_pkl     # cfg pkl
    SDK = StreamSDK(cfg_pkl, data_root)

    # input args
    audio_path = args.audio_path    # .wav
    source_path = args.source_path   # video|image
    output_path = args.output_path   # .mp4

    # Parse emo argument
    emo_value = args.emo
    if emo_value.lower() != "auto":
        try:
            emo_value = int(emo_value)
        except ValueError:
            print(f"Warning: Invalid emo value '{emo_value}', using default (4=Neutral)")
            emo_value = 4

    more_kwargs = {"setup_kwargs": {"emo": emo_value, "emo_model_path": args.emo_model_path}}

    # run
    # seed_everything(1024)
    run(SDK, audio_path, source_path, output_path, more_kwargs=more_kwargs)

