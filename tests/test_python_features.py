class Module:
    def __setattr__(self, name, value):
        print(f"Registering {name}")
        object.__setattr__(self, name, value)


def test_setattr():
    model = Module()

    model.weight = 10

    assert model.weight == 10


# test_setattr()
m = Module()
m.__setattr__("weight", 10)
print(m.weight)  # Output: 10


def layer1_parameters():
    yield "weight1"
    yield "bias1"


def model_parameters():
    yield from layer1_parameters()
    yield "weight2"


def test_yield_from():
    params = list(model_parameters())

    assert params == ["weight1", "bias1", "weight2"]


print(list(model_parameters()))  # Output: ['weight1', 'bias1', 'weight2']


import weakref


class Function:
    pass


def test_weakref():
    func = Function()
    ref = weakref.ref(func)

    assert ref() is func

    del func

    assert ref() is None
