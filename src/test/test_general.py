from collections.abc import Iterator
from itertools import count, islice

import pytest

from itrx import Itr


def test_itr_iter_protocol() -> None:
    data = [1, 2, 3]
    it = Itr(data)
    # __iter__ should return an iterator
    iterator = iter(it)
    assert hasattr(iterator, "__next__")
    # __next__ should yield items in order
    assert next(it) == 1
    assert next(iterator) == 2
    assert next(it) == 3
    with pytest.raises(StopIteration):
        next(it)


def test_itr_iter_and_next_independent() -> None:
    data = [10, 20]
    it = Itr(data)
    # __iter__ returns the underlying iterator, so iter(it) is the same as it._it
    assert iter(it) is it
    # __next__ advances the iterator
    assert it.__next__() == 10
    assert it.__next__() == 20
    with pytest.raises(StopIteration):
        it.__next__()


def test_consume_triggers_side_effects_and_consumes_all() -> None:
    side = []

    def gen() -> Iterator[int]:
        for v in (10, 20, 30):
            side.append(v)
            yield v

    itr = Itr(gen())
    assert side == []
    result = itr.consume()  # type: ignore[func-returns-value]
    assert result is None
    assert side == [10, 20, 30]
    # iterator should now be exhausted
    with pytest.raises(StopIteration):
        next(itr)


def test_consume_consumes_remaining_only() -> None:
    itr = Itr(iter([1, 2, 3, 4]))
    first = itr.next()
    assert first == 1
    itr.consume()
    # remaining items were consumed, collect yields empty tuple
    assert itr.collect() == ()


def test_consume_on_empty_iterator_no_error() -> None:
    itr: Itr[None] = Itr(())
    itr.consume()  # should not raise
    assert itr.collect() == ()


def test_repr_does_not_consume() -> None:
    it = Itr([1, 2]).map(str)
    assert repr(it).startswith("Itr(<map object at ")
    assert it.collect() == ("1", "2")


def test_iterate() -> None:
    assert Itr.iterate(1, lambda x: x * 2).take(5).collect() == (1, 2, 4, 8, 16)
    assert Itr.iterate("a", lambda s: s + "b").take(3).collect() == ("a", "ab", "abb")


def test_iterate_is_lazy() -> None:
    calls: list[int] = []

    def func(x: int) -> int:
        calls.append(x)
        return x + 1

    it = Itr.iterate(0, func)
    assert calls == []
    assert it.next() == 0
    assert calls == []
    assert it.next() == 1
    assert calls == [0]


def test_iterate_does_not_stop_at_none() -> None:
    assert Itr.iterate(None, lambda x: x).take(3).collect() == (None, None, None)


def test_iterate_independent() -> None:
    a = Itr.iterate(0, lambda x: x + 1)
    b = Itr.iterate(0, lambda x: x + 1)
    assert a.take(3).collect() == (0, 1, 2)
    assert b.take(3).collect() == (0, 1, 2)
    assert a.next() == 3


def test_successors() -> None:
    assert Itr.successors(1, lambda x: x * 10 if x < 1000 else None).collect() == (1, 10, 100, 1000)


def test_successors_single() -> None:
    assert Itr.successors(1, lambda _: None).collect() == (1,)


def test_successors_empty() -> None:
    def func(_: int) -> int:
        raise AssertionError("should not be called")

    assert Itr.successors(None, func).collect() == ()


def test_successors_yields_falsy_items() -> None:
    assert Itr.successors(3, lambda x: x - 1 if x > 0 else None).collect() == (3, 2, 1, 0)
    assert Itr.successors("ab", lambda s: s[1:] if s else None).collect() == ("ab", "b", "")


def test_successors_is_lazy() -> None:
    calls: list[int] = []

    def func(x: int) -> int | None:
        calls.append(x)
        return x + 1 if x < 2 else None

    it = Itr.successors(0, func)
    assert it.next() == 0
    assert calls == []
    assert it.collect() == (1, 2)
    assert calls == [0, 1, 2]
    with pytest.raises(StopIteration):
        it.next()
    assert calls == [0, 1, 2]


def test_successors_infinite() -> None:
    assert Itr.successors(0, lambda x: x + 1).take(100).eq(islice(count(), 100))
