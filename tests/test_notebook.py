import ast
import json
from pathlib import Path

from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_syntax():
    for path in ROOT.glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                compile(TransformerManager().transform_cell(source), f"{path.name}:{i}", "exec")


def load_definitions(filename, names, namespace):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse(TransformerManager().transform_cell("".join(cell["source"])))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace

def test_custom_cnn_output_and_gradients():
    import torch
    from torch import nn
    ns = load_definitions("cifar10_experiments.ipynb", {"ConfigurableCNN", "ImprovedCNN"}, {"torch": torch, "nn": nn})
    cfg = {"activation": "relu", "channels": [64, 32], "kernel_size": 4, "batch_norm": False, "dropout": 0.0}
    for model in (ns["ConfigurableCNN"](cfg), ns["ImprovedCNN"]()):
        x = torch.randn(2, 3, 32, 32)
        logits = model(x)
        assert logits.shape == (2, 10)
        loss = nn.CrossEntropyLoss()(logits, torch.tensor([0, 1]))
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
