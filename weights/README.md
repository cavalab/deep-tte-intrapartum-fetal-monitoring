# Selected model weights

- `marked.pt`: marked delivery-time and pH model.
- `competing.pt`: competing-risk delivery-time and pH model.

The two time-to-event models have accompanying configuration files and fixed
training statistics in `methods/pretrained_statistics.py`. They can be loaded
with `pretrained_models.load_pretrained_model`.
