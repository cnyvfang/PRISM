"""NR-IQA definitions shared by SSDA and benchmark evaluation."""


def build_metric(name, device):
    import pyiqa

    options = {}
    if name == "nima":
        options = {"base_model_name": "vgg16", "train_dataset": "ava", "num_classes": 10}
    return pyiqa.create_metric(name, device=device, **options).to(device).eval().requires_grad_(False)
