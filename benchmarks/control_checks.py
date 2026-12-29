import numpy as np


def distinct_arrays(box):
    """Count referenced NumPy backing buffers once, across ghost/physical views, tuples and attributes."""
    buffers, seen = {}, set()

    def visit(obj, name):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, np.ndarray):
            while isinstance(obj.base, np.ndarray):
                obj = obj.base
            if id(obj) not in buffers:
                buffers[id(obj)] = (name, obj.nbytes)
        elif isinstance(obj, (tuple, list)):
            for i, v in enumerate(obj):
                visit(v, name + f".{i}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                visit(v, name + f".{k}")
        elif hasattr(obj, "__dict__") and not isinstance(obj, type) and not callable(obj):
            for k, v in vars(obj).items():
                visit(v, name + "." + k)

    visit(box, "box")
    return buffers
