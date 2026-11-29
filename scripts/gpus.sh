# Sourced by the training scripts: `train ...` runs a training module on every GPU.
# With 2+ GPUs (Kaggle's T4 x2) it launches one process per GPU with torchrun (DDP);
# with one GPU or none it runs plain python.
NGPU="$(python -c 'import torch; print(max(torch.cuda.device_count(), 1))')"
echo "GPUs: $NGPU"
train() {
  if [ "$NGPU" -gt 1 ]; then
    torchrun --standalone --nproc_per_node "$NGPU" "$@"
  else
    python "$@"
  fi
}
