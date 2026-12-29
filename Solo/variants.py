"""Reusable frozen path-memory controls. Local dependency: solo.py only.

Each variant owns its module, so replacing the path update in a control can
never alter the complete method or another experiment. All per-song state
belongs to the individual returned by make().
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

NAMES = ('solo', 'one', 'zero')


def _load(name):
    source = Path(__file__).resolve().with_name('solo.py')
    spec = spec_from_file_location('_solo_path_' + name, source)
    model = module_from_spec(spec)
    spec.loader.exec_module(model)
    if name == 'solo':
        return model
    base = model._Past

    class Short(base):
        def move(self, prior, pos, sound):
            if name == 'one':
                # Encode just the latest transition from a blank path.
                return base.move(Short(), prior, pos, sound)
            # Retain the same latest auditory innovation as the full model.
            # Remove all added summaries of movement and position history.
            blank = Short()
            blank.mixed = blank.mixed[:-1] + (sound*10.,)
            return blank

    model._Past = Short
    return model


_MODELS = {name: _load(name) for name in NAMES}


def make(name):
    return _MODELS[name].make('solo')
