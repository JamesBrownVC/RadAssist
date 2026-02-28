# RadAssist — Local Ollama Setup
#
# After training in Colab, download from Google Drive (MyDrive/RadAssist/export/):
#   1. The .gguf file (e.g. unsloth.Q4_K_M.gguf)
#   2. The Modelfile
#
# Put both files in THIS directory, then run:
#   cd /path/to/RadAssist/model/
#   ollama create radassist -f Modelfile
#   ollama run radassist "Findings: 15mm nodule in right upper lobe."
#
# To test before training (using base Mistral):
#   ollama pull mistral:7b
#   ollama run mistral:7b
