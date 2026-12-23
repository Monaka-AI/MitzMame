# vLLM の cu129 のイメージに入っている torchcodec の代わりに置く（docker/gpu.sh）。
# v0.32.0-cu129 の torchcodec は CUDA 13 用で、読み込むと OSError になり vLLM が起動しない。
# ImportError なら、vLLM は「入っていない」とみなして進む。音声や動画を扱わないので、なくてよい。
raise ImportError("torchcodec は使わない（docker/no-torchcodec）")
