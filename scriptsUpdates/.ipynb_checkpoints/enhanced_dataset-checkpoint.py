import os
import numpy as np
import pandas as pd
import torch
import torchaudio
import librosa
import spacy
from torch.utils.data import Dataset
from transformers import Wav2Vec2Processor, BertTokenizer
import enhanced_config as config

# spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    nlp = None

def _safe_clip(arr, a_min, a_max):
    arr = np.asarray(arr, dtype=np.float32)
    return np.clip(arr, np.asarray(a_min, dtype=np.float32), np.asarray(a_max, dtype=np.float32))

def _safe_normalize(arr, norm):
    arr = np.asarray(arr, dtype=np.float32)
    norm = np.asarray(norm, dtype=np.float32)
    norm = np.where(norm == 0, 1.0, norm)
    return arr / norm

class EnhancedDementiaDataset(Dataset):
    def __init__(self, metadata_file: str, augment: bool = False):
        self.df = pd.read_csv(metadata_file)
        if not {"file_path", "transcription", "label"}.issubset(set(self.df.columns)):
            raise ValueError("Metadata CSV must contain file_path, transcription, label")
        self.df = self.df.dropna(subset=["file_path", "transcription", "label"]).reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def _extract_prosodic(self, audio_path: str, sr: int = config.SAMPLE_RATE):
        try:
            y, sr = librosa.load(audio_path, sr=sr, mono=True)
            if y.size < sr // 4:
                return np.zeros(config.PROSODIC_FEATURE_DIM, dtype=np.float32)

            pitches, mags = librosa.piptrack(y=y, sr=sr, threshold=0.1)
            idx = mags.argmax(axis=0)
            pitch_track = pitches[idx, np.arange(pitches.shape[1])]
            pitch_track = pitch_track[pitch_track > 0]

            if pitch_track.size > 3:
                mean_pitch = float(np.mean(pitch_track))
                std_pitch = float(np.std(pitch_track))
                jitter = float(std_pitch / max(mean_pitch, 1e-6))
            else:
                mean_pitch = std_pitch = jitter = 0.0

            rms = librosa.feature.rms(y=y)[0]
            mean_energy = float(np.mean(rms))
            std_energy = float(np.std(rms))

            sc = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            mean_sc = float(np.mean(sc))

            feats = np.array([mean_pitch, std_pitch, jitter, mean_energy, std_energy, mean_sc], dtype=np.float32)
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
            feats = _safe_clip(feats, config.PROSODIC_CLIP_MIN, config.PROSODIC_CLIP_MAX)
            feats = _safe_normalize(feats, config.PROSODIC_NORM)
            return feats
        except Exception:
            return np.zeros(config.PROSODIC_FEATURE_DIM, dtype=np.float32)

    def _extract_paralinguistic(self, text: str):
        if nlp is None or not isinstance(text, str) or not text.strip():
            return np.zeros(config.PARALINGUISTIC_FEATURE_DIM, dtype=np.float32)
        try:
            doc = nlp(text)
            words = [t for t in doc if not t.is_punct and not t.is_space]
            wc = float(len(words))
            speech_rate = wc

            lexemes = [t.lemma_.lower() for t in words if t.is_alpha]
            unique = float(len(set(lexemes)))
            ttr = float(unique / max(wc, 1.0))

            punct = float(len([t for t in doc if t.is_punct]))
            pause_rate = float(punct / max(wc, 1.0))

            sents = list(doc.sents)
            avg_sent_len = float(
                np.mean([len([t for t in s if not t.is_punct and not t.is_space]) for s in sents])
            ) if sents else 0.0

            feats = np.array([speech_rate, ttr, pause_rate, avg_sent_len], dtype=np.float32)
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
            feats = _safe_clip(feats, config.PARALINGUISTIC_CLIP_MIN, config.PARALINGUISTIC_CLIP_MAX)
            feats = _safe_normalize(feats, config.PARALINGUISTIC_NORM)
            return feats
        except Exception:
            return np.zeros(config.PARALINGUISTIC_FEATURE_DIM, dtype=np.float32)

    def _apply_speed_perturb(self, wav, rate):
        effects = [["speed", str(rate)], ["rate", str(config.SAMPLE_RATE)]]
        out, _ = torchaudio.sox_effects.apply_effects_tensor(wav.unsqueeze(0), config.SAMPLE_RATE, effects)
        return out.squeeze(0)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        audio_path = row["file_path"]
        text = str(row["transcription"])
        label = int(row["label"])

        # Audio load
        try:
            wav, sr = torchaudio.load(audio_path)
            if sr != config.SAMPLE_RATE:
                wav = torchaudio.transforms.Resample(orig_freq=sr, new_freq=config.SAMPLE_RATE)(wav)
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)

            # Speed perturbation for training only
            if self.augment and config.USE_SPEED_PERTURB:
                rate = np.random.choice(config.SPEED_PERTURB_RATES)
                if abs(rate - 1.0) > 1e-6:
                    try:
                        wav = self._apply_speed_perturb(wav, rate)
                    except Exception:
                        pass

            audio_np = wav.squeeze(0).numpy().astype(np.float32)
        except Exception:
            audio_np = np.zeros(config.SAMPLE_RATE, dtype=np.float32)

        prosodic = self._extract_prosodic(audio_path)
        paralin = self._extract_paralinguistic(text)

        return {
            "raw_audio": audio_np,
            "transcription": text,
            "prosodic_features": prosodic.astype(np.float32),
            "paralinguistic_features": paralin.astype(np.float32),
            "label": label,
        }

def get_processors():
    acoustic_processor = Wav2Vec2Processor.from_pretrained(config.ACOUSTIC_MODEL_NAME)
    linguistic_tokenizer = BertTokenizer.from_pretrained(config.LINGUISTIC_MODEL_NAME)
    return acoustic_processor, linguistic_tokenizer
