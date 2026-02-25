import io
import os
import sys

import numpy as np


# ==========================================================
# STUDENT RESEARCH CODE: AudioDec integration
# ==========================================================


_RUNTIME = None


def _resample(waveform, from_sr, to_sr, torch_mod, torchaudio_mod):
    if from_sr == to_sr:
        return waveform

    if torchaudio_mod is not None:
        return torchaudio_mod.functional.resample(waveform, from_sr, to_sr)

    n_in = waveform.size(-1)
    n_out = max(1, int(round(n_in * float(to_sr) / float(from_sr))))
    src = waveform.detach().cpu().numpy().reshape(-1)
    src_idx = np.linspace(0.0, 1.0, num=n_in, endpoint=True)
    dst_idx = np.linspace(0.0, 1.0, num=n_out, endpoint=True)
    out = np.interp(dst_idx, src_idx, src).astype(np.float32)
    return torch_mod.from_numpy(out).view(1, 1, -1).to(waveform.device)


def _get_runtime():
    global _RUNTIME
    if _RUNTIME is not None:
        return _RUNTIME

    repo_root = os.path.dirname(os.path.abspath(__file__))
    audiodec_root = os.path.join(repo_root, "AudioDec")
    if audiodec_root not in sys.path:
        sys.path.insert(0, audiodec_root)

    import torch

    try:
        import torchaudio
    except Exception:
        torchaudio = None

    from utils.audiodec import AudioDec, assign_model

    model_name = os.getenv("AUDIODEC_MODEL", "libritts_v1")
    tx_device = os.getenv("AUDIODEC_TX_DEVICE", "cpu")
    rx_device = os.getenv("AUDIODEC_RX_DEVICE", "cpu")
    input_sr = int(os.getenv("AUDIODEC_INPUT_SR", "16000"))

    model_sr, encoder_checkpoint, decoder_checkpoint = assign_model(model_name)

    codec = AudioDec(tx_device=tx_device, rx_device=rx_device)
    codec.load_transmitter(encoder_checkpoint)
    codec.load_receiver(encoder_checkpoint, decoder_checkpoint)

    _RUNTIME = {
        "torch": torch,
        "torchaudio": torchaudio,
        "codec": codec,
        "input_sr": input_sr,
        "model_sr": model_sr,
        "tx_device": tx_device,
        "rx_device": rx_device,
    }
    return _RUNTIME


def my_encoder_logic(audio_frame):
    """
    INPUT: audio_frame (NumPy array, dtype=int16)
    OUTPUT: compressed_bytes (bytes)

    --------------------------------
    Example Neural Codec Logic (Commented Out):
    ----------------------------------------
    # [STEP 1] Normalize to [-1.0, 1.0]
    # x = audio_frame.astype(np.float32) / 32768.0

    # [STEP 2] Neural Inference
    # tensor_in = torch.from_numpy(x).to(device)
    # with torch.no_grad():
    # compressed_tokens = model.encode(tensor_in)

    # [STEP 3] Convert to Bytes for transport
    # return compressed_tokens.cpu().numpy().tobytes()
    """

    # AudioDec Encoding Logic:
    # ----------------------------
    # Start your implementation below
    runtime = _get_runtime()
    torch_mod = runtime["torch"]
    codec = runtime["codec"]

    frame = np.asarray(audio_frame, dtype=np.int16)
    frame_len = int(frame.shape[0])
    x = torch_mod.from_numpy(frame.astype(np.float32) / 32768.0).view(1, 1, -1).to(runtime["tx_device"])
    x = _resample(x, runtime["input_sr"], runtime["model_sr"], torch_mod, runtime["torchaudio"])

    with torch_mod.no_grad():
        z = codec.tx_encoder.encode(x)
        idx = codec.tx_encoder.quantize(z)

    payload = io.BytesIO()
    np.savez_compressed(
        payload,
        idx=idx.detach().cpu().numpy(),
        frame_len=np.array([frame_len], dtype=np.int32),
    )
    compressed = payload.getvalue()
    # Stop your implementation here
    # ---------------------------

    return compressed


def my_decoder_logic(compressed_bytes):
    """
    INPUT: compressed_bytes (bytes)
    OUTPUT: audio_frame (NumPy array, dtype=int16)

    ----------------------------------------
    Example Neural Decodec Logic (Commented Out):
    ----------------------------------------
    # [STEP 1] Convert bytes back to Tensor/Array
    # tokens = np.frombuffer(compressed_bytes, dtype=np.int16)

    # [STEP 2] Neural Reconstruction
    # with torch.no_grad():
    # reconstructed_float = model.decode(tokens)

    # [STEP 3] Denormalize and cast back to PCM
    # pcm = (reconstructed_float * 32767.0).astype(np.int16)
    """

    # AudioDec Decoding Logic:
    # ----------------------------
    # Start your implementation below
    runtime = _get_runtime()
    torch_mod = runtime["torch"]
    codec = runtime["codec"]

    if not isinstance(compressed_bytes, (bytes, bytearray)):
        compressed_bytes = bytes(compressed_bytes)

    with np.load(io.BytesIO(compressed_bytes), allow_pickle=False) as pack:
        idx_np = pack["idx"]
        frame_len = int(pack["frame_len"][0])

    idx = torch_mod.from_numpy(idx_np).to(runtime["rx_device"])
    with torch_mod.no_grad():
        zq = codec.rx_encoder.lookup(idx)
        y = codec.decoder.decode(zq)

    y = y.reshape(1, 1, -1)
    y = _resample(y, runtime["model_sr"], runtime["input_sr"], torch_mod, runtime["torchaudio"])
    y = y.reshape(-1)

    if y.numel() < frame_len:
        y = torch_mod.nn.functional.pad(y, (0, frame_len - y.numel()))
    y = y[:frame_len]

    pcm = (torch_mod.clamp(y, min=-1.0, max=1.0) * 32767.0).to(torch_mod.int16)
    audio_frame = pcm.detach().cpu().numpy()
    # Stop your implementation here
    # ---------------------------

    return audio_frame


# --- ALGORITHMIC DELAY ---
# Keep 0.0 unless you want to report a specific fixed lookahead.
LOOKAHEAD_MS = 0.0
