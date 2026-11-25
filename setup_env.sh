#!/bin/bash

# Get the directory of the Bash script
scriptDir=$(dirname -- "$(readlink -f -- "$BASH_SOURCE")")
echo "Script directory: $scriptDir"
# Create a virtual environment in the same directory as the script
python3 -m venv "$scriptDir/BreathingBehaviourVenv"
echo "Virtual environment created: $scriptDir/BreathingBehaviourVenv"
# Activate the virtual environment
source "$scriptDir/BreathingBehaviourVenv/bin/activate"
pip install --upgrade pip

# Install requirements from the same directory as the script
python3 -m pip install -r "$scriptDir/requirements.txt"
echo "Requirements installed from: $scriptDir/requirements.txt"

# local pyriodic package:
pip install /Users/au661930/Library/CloudStorage/OneDrive-Aarhusuniversitet/Dokumenter/projects/_BehaviouralBreathing/pyriodic

# for widgets to work in jupyter la

echo "Virtual environment setup complete."
# make it jupyter kernel
python3 -m ipykernel install --user --name=BreathingBehaviourAnalysis

echo "Done!"