import itertools
from typing import Never, assert_type

import pytest

from itrx import Itr


def test_chain() -> None:
    it = Itr([1, 2]).chain([3, 4])
    assert it.collect() == (1, 2, 3, 4)


def test_chain_many() -> None:
    assert Itr([1]).chain([2], (), range(3, 5), "a").collect() == (1, 2, 3, 4, "a")
    assert Itr([1, 2]).chain().collect() == (1, 2)


def test_intersperse() -> None:
    it = Itr([1, 2, 3]).intersperse(0)
    assert it.collect() == (1, 0, 2, 0, 3)


def test_pairwise_basic() -> None:
    it = Itr([1, 2, 3, 4]).pairwise()
    assert it.collect() == ((1, 2), (2, 3), (3, 4))


def test_pairwise_empty() -> None:
    it = Itr[int]([]).pairwise()
    assert it.collect() == ()


def test_pairwise_single_element() -> None:
    it = Itr([42]).pairwise()
    assert it.collect() == ()


def test_pairwise_strings() -> None:
    it = Itr(["a", "b", "c"]).pairwise()
    assert it.collect() == (("a", "b"), ("b", "c"))


def test_pairwise_consumes_iterator() -> None:
    data = [10, 20, 30]
    it = Itr(data)
    pairs = it.pairwise().collect()
    assert pairs == ((10, 20), (20, 30))
    # After pairwise, original iterator is consumed
    assert it.collect() == ()


def test_copy() -> None:
    it = Itr(range(5))
    itc = it.copy()
    # consume the original
    it.collect()
    # copy is unaffected
    assert itc.next() == 0
    assert itc.next() == 1


def test_interleave_equal_length() -> None:
    it1 = Itr([1, 3, 5])
    it2 = Itr([2, 4, 6])
    result = it1.interleave(it2)
    assert result.collect() == (1, 2, 3, 4, 5, 6)


def test_interleave_first_longer() -> None:
    it1 = Itr([1, 3, 5, 7])
    it2 = Itr([2, 4])
    result = it1.interleave(it2)
    # When one iterable is exhausted, the remainder of the other is yielded in order
    assert result.collect() == (1, 2, 3, 4, 5, 7)


def test_interleave_second_longer() -> None:
    it1 = Itr([1, 3])
    it2 = Itr([2, 4, 6, 8])
    result = it1.interleave(it2)
    assert result.collect() == (1, 2, 3, 4, 6, 8)


def test_interleave_empty_first() -> None:
    it1: Itr[int] = Itr([])
    it2 = Itr([2, 4, 6])
    result = it1.interleave(it2)
    assert result.collect() == (2, 4, 6)


def test_interleave_empty_second() -> None:
    it1 = Itr([1, 3, 5])
    it2: Itr[int] = Itr([])
    result = it1.interleave(it2)
    assert result.collect() == (1, 3, 5)


def test_interleave_both_empty() -> None:
    it1: Itr[int] = Itr([])
    it2: Itr[int] = Itr([])
    result = it1.interleave(it2)
    assert result.collect() == ()


def test_interleave_strings() -> None:
    it1 = Itr(["a", "c", "e"])
    it2 = Itr(["b", "d", "f"])
    result = it1.interleave(it2)
    assert result.collect() == ("a", "b", "c", "d", "e", "f")


def test_partition_basic() -> None:
    it = Itr([1, 2, 3, 4, 5, 6])
    even, odd = it.partition(lambda x: x % 2 == 0)
    assert even.collect() == (2, 4, 6)
    assert odd.collect() == (1, 3, 5)


def test_partition_all_true() -> None:
    it = Itr([2, 4, 6])
    even, odd = it.partition(lambda x: x % 2 == 0)
    assert even.collect() == (2, 4, 6)
    assert odd.collect() == ()


def test_partition_all_false() -> None:
    it = Itr([1, 3, 5])
    even, odd = it.partition(lambda x: x % 2 == 0)
    assert even.collect() == ()
    assert odd.collect() == (1, 3, 5)


def test_partition_empty() -> None:
    it: Itr[int] = Itr([])
    a, b = it.partition(lambda _: True)
    assert a.collect() == ()
    assert b.collect() == ()


def test_partition_predicate_side_effect() -> None:
    calls = []

    def pred(x: int) -> bool:
        calls.append(x)
        return x > 2

    it = Itr([1, 2, 3])
    a, b = it.partition(pred)
    assert calls == []  # lazy
    assert a.collect() == (3,)
    assert b.collect() == (1, 2)
    # each item is tested exactly once, the non-matching ones being buffered for b
    assert calls == [1, 2, 3]


def test_partition_interleaved_consumption() -> None:
    evens, odds = Itr(range(10)).partition(lambda x: x % 2 == 0)
    assert (evens.next(), odds.next(), odds.next(), evens.next()) == (0, 1, 3, 2)
    assert evens.collect() == (4, 6, 8)
    assert odds.collect() == (5, 7, 9)


def test_partition_infinite() -> None:
    small, big = Itr(itertools.count()).partition(lambda x: x < 3)
    assert big.take(3).collect() == (3, 4, 5)
    assert small.take(3).collect() == (0, 1, 2)


def test_repeat_basic() -> None:
    it = Itr([1, 2, 3]).repeat(2)
    assert it.collect() == (1, 2, 3, 1, 2, 3)


def test_repeat_invalid() -> None:
    with pytest.raises(ValueError):
        Itr([1, 2, 3]).repeat(-1)


def test_repeat_zero() -> None:
    it = Itr([1, 2, 3]).repeat(0)
    # Repeating zero times should yield nothing
    assert it.collect() == ()


def test_repeat_one() -> None:
    it = Itr([4, 5]).repeat(1)
    # Repeating once should yield the original sequence
    assert it.collect() == (4, 5)


def test_repeat_one_returns_new_itr() -> None:
    # repeat(1) behaves like any other n: a new Itr is returned and the original is left exhausted
    it = Itr([4, 5])
    repeated = it.repeat(1)
    assert repeated is not it
    assert repeated.collect() == (4, 5)
    assert it.collect() == ()


def test_repeat_empty_iterable() -> None:
    it: Itr[int] = Itr([]).repeat(3)
    # Repeating an empty iterable should yield nothing
    assert it.collect() == ()


def test_repeat_large_n() -> None:
    it = Itr([7]).repeat(5)
    assert it.collect() == (7, 7, 7, 7, 7)


def test_repeat_consumes_original() -> None:
    it = Itr([1, 2])
    repeated = it.repeat(2)
    # After repeat, the original iterator is exhausted
    assert repeated.collect() == (1, 2, 1, 2)
    assert it.collect() == ()


def test_itr_cycle_basic() -> None:
    it = Itr([1, 2, 3]).cycle()
    assert it.take(7).collect() == (1, 2, 3, 1, 2, 3, 1)


def test_itr_cycle_empty() -> None:
    it: Itr[int] = Itr([]).cycle()
    assert it.take(5).collect() == ()


def test_batched() -> None:
    it = Itr(range(15)).batched(6)
    assert it.next() == tuple(range(6))
    assert it.next() == tuple(range(6, 12))
    assert it.next() == tuple(range(12, 15))
    with pytest.raises(StopIteration):
        it.next()


def test_batched_empty() -> None:
    it: Itr[tuple[Never, ...]] = Itr([]).batched(6)
    with pytest.raises(StopIteration):
        it.next()

    with pytest.raises(ValueError):
        Itr(range(5)).batched(-1).collect()


def test_batched_invalid() -> None:
    with pytest.raises(ValueError):
        Itr([]).batched(0)


def test_rolling() -> None:
    it = Itr(range(5)).rolling(3)
    assert next(it) == (0, 1, 2)
    assert next(it) == (1, 2, 3)
    assert next(it) == (2, 3, 4)
    with pytest.raises(StopIteration):
        next(it)


def test_rolling_empty() -> None:
    with pytest.raises(ValueError):
        Itr(range(5)).rolling(0)

    it: Itr[tuple[int, ...]] = Itr(range(0)).rolling(3)
    with pytest.raises(StopIteration):
        next(it)

    it = Itr([0, 1]).rolling(3)
    with pytest.raises(StopIteration):
        next(it)

    it = Itr([0, 1, 2]).rolling(3)
    it.next()
    with pytest.raises(StopIteration):
        next(it)


def test_product() -> None:
    a = Itr("abc").product(range(2)).collect()
    assert len(a) == 6
    assert a[0] == ("a", 0)
    assert a[-1] == ("c", 1)


def test_product_empty() -> None:
    a = Itr("abc").product(range(0)).collect()
    assert len(a) == 0

    with pytest.raises(StopIteration):
        Itr("").product(range(0)).next()


def test_product_single_empty() -> None:
    a = Itr("a").product(range(0)).collect()
    assert len(a) == 0

    with pytest.raises(StopIteration):
        Itr("a").product(range(0)).next()


def test_combinations() -> None:
    pairs = Itr("abc").combinations(2)
    assert_type(pairs, Itr[tuple[str, str]])
    assert pairs.collect() == (("a", "b"), ("a", "c"), ("b", "c"))
    triples = Itr(range(4)).combinations(3)
    assert_type(triples, Itr[tuple[int, ...]])
    assert triples.collect() == ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))


def test_combinations_edge_cases() -> None:
    assert Itr("aa").combinations(2).collect() == (("a", "a"),)
    assert Itr("abc").combinations(0).collect() == ((),)
    assert Itr("ab").combinations(3).collect() == ()
    assert Itr("").combinations(1).collect() == ()
    with pytest.raises(ValueError):
        Itr("abc").combinations(-1)


def test_permutations() -> None:
    pairs = Itr("abc").permutations(2)
    assert_type(pairs, Itr[tuple[str, str]])
    assert pairs.collect() == (("a", "b"), ("a", "c"), ("b", "a"), ("b", "c"), ("c", "a"), ("c", "b"))
    full = Itr(range(3)).permutations()
    assert_type(full, Itr[tuple[int, ...]])
    assert full.collect() == tuple(itertools.permutations(range(3)))


def test_permutations_edge_cases() -> None:
    assert Itr("aa").permutations().collect() == (("a", "a"), ("a", "a"))
    assert Itr("abc").permutations(0).collect() == ((),)
    assert Itr("ab").permutations(3).collect() == ()
    assert Itr("").permutations().collect() == ((),)
    with pytest.raises(ValueError):
        Itr("abc").permutations(-1)


def test_combinations_permutations_lazy() -> None:
    pulled: list[int] = []
    c = Itr(range(3)).inspect(pulled.append).combinations(2)
    p = Itr(range(3)).inspect(pulled.append).permutations()
    assert pulled == []
    assert c.next() == (0, 1)
    assert p.next() == (0, 1, 2)
    assert pulled == [0, 1, 2, 0, 1, 2]


def test_product_lazy() -> None:
    pulled: list[int] = []
    p = Itr(range(3)).inspect(pulled.append).product("ab")
    assert pulled == []
    assert p.take(3).collect() == ((0, "a"), (0, "b"), (1, "a"))
    assert pulled == [0, 1]
    assert Itr(itertools.count()).product(()).collect() == ()


def test_inspect() -> None:
    total = 0

    def log(x: int) -> None:
        nonlocal total
        total += x

    Itr(range(10)).inspect(log).consume()
    assert total == 45


def test_unzip_basic() -> None:
    data = [(1, "a"), (2, "b"), (3, "c")]
    itr = Itr(data)
    first, second = itr.unzip()  # type: ignore[var-annotated]
    assert tuple(first) == (1, 2, 3)
    assert tuple(second) == ("a", "b", "c")


def test_unzip_empty() -> None:
    itr = Itr([])  # type: ignore[var-annotated]
    first, second = itr.unzip()  # type: ignore[var-annotated]
    assert tuple(first) == ()
    assert tuple(second) == ()


def test_unzip_iterator_consumption() -> None:
    data = [(10, 20), (30, 40)]
    itr = Itr(data)
    first, second = itr.unzip()  # type: ignore[var-annotated]
    # Both can be iterated independently
    assert next(first) == 10
    assert next(second) == 20
    assert next(first) == 30
    assert next(second) == 40
    with pytest.raises(StopIteration):
        next(first)
    with pytest.raises(StopIteration):
        next(second)


def test_unzip_with_different_types() -> None:
    data = [(1, None), (2, 3.5), (3, "x")]
    itr = Itr(data)
    first, second = itr.unzip()  # type: ignore[var-annotated]
    assert tuple(first) == (1, 2, 3)
    assert tuple(second) == (None, 3.5, "x")


def test_pick_pairs() -> None:
    data = [(1, "a"), (2, "b"), (3, "c")]
    assert Itr(data).pick(0).collect() == (1, 2, 3)
    assert Itr(data).pick(1).collect() == ("a", "b", "c")


def test_pick_sequences() -> None:
    data = [[1, 2, 3], [4, 5, 6]]
    assert Itr(data).pick(2).collect() == (3, 6)
    assert Itr(data).pick(-3).collect() == (1, 4)
    assert Itr(["ab", "cd"]).pick(1).collect() == ("b", "d")


def test_pick_mappings() -> None:
    data = [{"x": 1, "y": 2}, {"x": 3, "y": 4}]
    assert Itr(data).pick("y").collect() == (2, 4)


def test_pick_empty() -> None:
    assert Itr[tuple[int, int]]([]).pick(0).collect() == ()


def test_pick_is_lazy() -> None:
    it = Itr(itertools.count()).map(lambda i: (i, i * i)).pick(1)
    assert it.take(4).collect() == (0, 1, 4, 9)


def test_pick_missing() -> None:
    it = Itr([(1, 2), (3,)]).pick(1)
    assert it.next() == 2
    with pytest.raises(IndexError):
        it.next()
    with pytest.raises(KeyError):
        Itr([{"a": 1}]).pick("b").next()


def test_zip_basic() -> None:
    a = Itr([1, 2, 3])
    b = [4, 5, 6]
    result = a.zip(b).collect(list)
    assert result == [(1, 4), (2, 5), (3, 6)]


def test_zip_left_shorter() -> None:
    a = Itr([1, 2])
    b = [3, 4, 5]
    result = a.zip(b).collect(list)
    assert result == [(1, 3), (2, 4)]


def test_zip_right_shorter() -> None:
    a = Itr([1, 2, 3])
    b = [4]
    result = a.zip(b).collect(list)
    assert result == [(1, 4)]


def test_zip_empty_left() -> None:
    a = Itr([])  # type: ignore[var-annotated]
    b = [1, 2, 3]
    result = a.zip(b).collect(list)
    assert result == []


def test_zip_empty_right() -> None:
    a = Itr([1, 2, 3])
    b = []  # type: ignore[var-annotated]
    result = a.zip(b).collect(list)
    assert result == []


def test_zip_both_empty() -> None:
    a = Itr([])  # type: ignore[var-annotated]
    b = []  # type: ignore[var-annotated]
    result = a.zip(b).collect(list)
    assert result == []


def test_zip_with_different_types() -> None:
    a = Itr([1, 2, 3])
    b = ["a", "b", "c"]
    result = a.zip(b).collect(list)
    assert result == [(1, "a"), (2, "b"), (3, "c")]


def test_tee_default_two_returns_two_independent_itrs() -> None:
    i = Itr([0, 1, 2])
    a, b = i.tee()  # default n=2
    assert isinstance(a, Itr)
    assert isinstance(b, Itr)
    # Both should yield the full sequence independently
    assert list(a) == [0, 1, 2]
    assert list(b) == [0, 1, 2]
    # but i is now consumed
    with pytest.raises(StopIteration):
        next(i)


def test_tee_with_n_creates_independent_copies_and_preserves_items() -> None:
    i = Itr([1, 2, 3, 4])
    a, b, c = i.tee(3)
    # a consumes one item
    first = next(a)
    assert first == 1
    # b and c should still be able to produce the whole sequence from the start
    assert list(b) == [1, 2, 3, 4]
    assert list(c) == [1, 2, 3, 4]
    # a should continue from where it left off
    assert list(a) == [2, 3, 4]


def test_tee_returns_correct_number_of_iterators() -> None:
    i = Itr([10, 20])
    tees = i.tee(1)
    assert isinstance(tees, tuple)
    assert len(tees) == 1
    assert isinstance(tees[0], Itr)
    assert list(tees[0]) == [10, 20]


def test_tee_raises_value_error_for_invalid_n() -> None:
    i = Itr([1, 2, 3])
    with pytest.raises(ValueError):
        i.tee(0)
    # the underlying iterator is not consumed
    assert i.collect() == (1, 2, 3)


def test_tee_iterators_are_distinct_objects() -> None:
    i = Itr([7, 8, 9])
    a, b = i.tee(2)
    assert a is not b
    assert a is not i
    assert b is not i
    # ensure both still yield the same items
    assert list(a) == [7, 8, 9]
    assert list(b) == [7, 8, 9]


def test_zip_longest_equal_length() -> None:
    assert Itr([1, 2]).zip_longest("ab").collect() == ((1, "a"), (2, "b"))


def test_zip_longest_left_longer() -> None:
    assert Itr([1, 2, 3]).zip_longest("a").collect() == ((1, "a"), (2, None), (3, None))


def test_zip_longest_right_longer_with_fillvalue() -> None:
    assert Itr([1]).zip_longest("abc", fillvalue=0).collect() == ((1, "a"), (0, "b"), (0, "c"))


def test_zip_longest_both_empty() -> None:
    assert Itr[int]([]).zip_longest([]).collect() == ()


def test_interleave_many() -> None:
    assert Itr([1, 4, 7]).interleave([2, 5], [3]).collect() == (1, 2, 3, 4, 5, 7)
    assert Itr[int]([]).interleave([1, 2], [], [3]).collect() == (1, 3, 2)
    assert Itr([1, 2]).interleave().collect() == (1, 2)


def test_zip_strict() -> None:
    assert Itr([1, 2]).zip("ab", strict=True).collect() == ((1, "a"), (2, "b"))
    it = Itr([1, 2, 3]).zip("ab", strict=True)
    # lazy: the mismatch is only detected when the shorter input runs out
    assert it.next() == (1, "a")
    with pytest.raises(ValueError):
        it.collect()
    assert Itr([1, 2, 3]).zip("ab").collect() == ((1, "a"), (2, "b"))


def test_compress() -> None:
    assert Itr("abcde").compress([1, 0, 1, 0, 1]).collect() == ("a", "c", "e")
    # stops at the shorter input
    assert Itr("abcde").compress([True, True]).collect() == ("a", "b")
    assert Itr(itertools.count()).compress(itertools.cycle([0, 0, 1])).take(3).collect() == (2, 5, 8)
