# AudioDec Transformer Codec Analysis

Benchmark and analyze AudioDec, a Transformer-based neural audio codec, against target specs:

- **Latency**: < 20ms
- **Bitrate**: 8-16 kbps
- **Quality**: PESQ <= 3.5, STOI > 0.9

## Quick Start

```bash
# 1. Clone this repo
git clone https://github.com/bharani1990/Transformer_PreTrained_Audio_Codec.git
cd Transformer_PreTrained

# 2. Clone AudioDec
git clone https://github.com/facebookresearch/AudioDec.git

# 3. make a file inside __ini__.py inside AudioDec to make it visible across the project
cd AudioDec && touch __init__.py

# 4. Download pretrained models
wget https://github.com/facebookresearch/AudioDec/releases/download/pretrain_models_v02/exp.zip
unzip exp.zip
rm exp.zip

# 5. Move models into AudioDec
rm -rf AudioDec/exp
mv exp AudioDec/

# 6. Download LibriSpeech test data (optional - for testing)
# The notebook expects audio files in data/raw/test-clean/
# Download from http://www.openslr.org/12 or use your own audio

# 7. Install dependencies
uv sync

# 8. Run the notebook - the last cell typically compares all the models
Run all inside the audiodec_demo.ipynb after setting up the kernel to run
```
