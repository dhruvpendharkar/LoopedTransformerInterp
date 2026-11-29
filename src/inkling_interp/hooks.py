from __future__ import annotations

from contextlib import AbstractContextManager


class HookSession(AbstractContextManager):
    """Pass counters are layer visits, reset for every forward/session."""

    def __init__(self, wrapper):
        self.wrapper = wrapper
        self.handles = []
        self.pass_index = 0
        self.visits = -1
        self.layer = -1

    def add(self, handle):
        self.handles.append(handle)
        return handle

    def __enter__(self):
        for index, layer in enumerate(self.wrapper.llm.layers):

            def count(module, args, kwargs, index=index):
                self.visits += 1
                self.layer = index
                if index == self.wrapper.start:
                    self.pass_index += 1

            self.add(layer.register_forward_pre_hook(count, with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for handle in reversed(self.handles):
            handle.remove()
        self.handles.clear()


def argument(args, kwargs, position, name):
    return args[position] if len(args) > position else kwargs[name]


def replace_argument(args, kwargs, position, name, value):
    args, kwargs = list(args), dict(kwargs)
    if len(args) > position:
        args[position] = value
    else:
        kwargs[name] = value
    return tuple(args), kwargs
