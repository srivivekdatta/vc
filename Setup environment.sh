#!/bin/bash

# Create conda environment for IndicF5
echo "Creating conda environment for IndicF5..."
conda create -n indicf5 python=3.10 -y
eval "$(conda shell.bash hook)"
conda activate indicf5

# Install IndicF5 from source
echo "Installing IndicF5..."
pip install git+https://github.com/ai4bharat/IndicF5.git

# Install additional dependencies for training
pip install torch torchvision torchaudio
pip install transformers datasets librosa soundfile tensorboard

# Clone the IndicF5 repository for training scripts
echo "Cloning IndicF5 repository..."
git clone https://github.com/AI4Bharat/IndicF5.git
cd IndicF5

echo "Environment setup complete!"
