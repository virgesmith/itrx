# `Itr` v0.5.2 class documentation

A chainable, lazy iterator adaptor inspired by Rust's Iterator trait.

Provides a composable API for functional-style iteration and transformation over Python iterables.

## Public methods

### `__init__`

```python
__init__(self, it: Iterable[T]) -> None
```

Initialize the Itr with an iterable.

**Args:**\
it (Iterable[T]): The iterable to wrap.

### `__iter__`

```python
__iter__(self) -> Iterator[T]
```

Implement the iter method of the Iterator protocol.

### `__next__`

```python
__next__(self) -> T
```

Implement the next method of the Iterator protocol.

### `accumulate`

```python
accumulate(self, func: Callable[[T, T], T] | None = None, *, initial: T | None = None) -> Itr[T]
```

Return an iterator over the running results of applying the function (or sum by default) to the items.

Unlike `reduce` or `fold`, this does not collapse the iterator.

**Args:**\
func (Callable[[T, T], T] | None): A binary function to accumulate results. Defaults to addition.\
initial (T | None): An optional starting value. If specified, this value will be the first element of\
the resulting iterator.

**Returns:**\
Itr[T]: An iterator of accumulated results.

**Example:**

```python
>>> list(Itr([1, 2, 3]).accumulate())
[1, 3, 6]
>>> list(Itr([2, 3, 4]).accumulate(lambda x, y: x * y))
[2, 6, 24]
```

### `all`

```python
all(self, predicate: Predicate[T] = bool) -> bool
```

Return True if all elements in the iterator satisfy the predicate (by default, if all are truthy).

Short-circuits at the first failure. An empty iterator returns True.

**Args:**\
predicate (Callable[[T], bool]): A function to test each element. Defaults to `bool` (truthiness).

**Returns:**\
bool: True if all elements satisfy the predicate, False otherwise.

**Example:**

```python
>>> Itr([1, 2, 0]).all()
False
>>> Itr([2, 4, 6]).all(lambda x: x % 2 == 0)
True
```

### `all_equal`

```python
all_equal(self) -> bool
```

Return True if all elements in the iterator are equal to each other (like Rust itertools' `all_equal`).

Items are compared to the first by equality, so they do not need to be hashable. Short-circuits at the first
mismatch, so on an infinite iterator it returns only if a mismatch exists. An empty iterator returns True.

**Returns:**\
bool: True if all elements are equal, False otherwise.

**Example:**

```python
>>> Itr([(1, 2), (1, 2), (1, 2)]).all_equal()
True
>>> Itr("aab").all_equal()
False
```

### `any`

```python
any(self, predicate: Predicate[T] = bool) -> bool
```

Return True if any element in the iterator satisfies the predicate (by default, if any is truthy).

Short-circuits at the first success. An empty iterator returns False.

**Args:**\
predicate (Callable[[T], bool]): A function to test each element. Defaults to `bool` (truthiness).

**Returns:**\
bool: True if any element satisfies the predicate, False otherwise.

**Example:**

```python
>>> Itr([0, "", None]).any()
False
>>> Itr([1, 2, 3]).any(lambda x: x > 2)
True
```

### `batched`

```python
batched(self, n: int) -> Itr[tuple[T, ...]]
```

Groups the elements of the iterator into batches of size `n`.

**Args:**\
n (int): The size of each batch. Must be at least 1.

**Returns:**\
Itr[tuple[T, ...]]: An iterator yielding tuples of up to `n` elements from the original iterator.

**Raises:**\
ValueError: If `n` is less than 1.

**Example:**

```python
>>> list(Itr(range(7)).batched(3))
[(0, 1, 2), (3, 4, 5), (6,)]
```

### `chain`

```python
chain(self, *others: Iterable[U]) -> Itr[T | U]
```

Chain this iterator with one or more other iterables.

Yields all items from self followed by all items from each of the others in turn.

**Args:**\
*others (Iterable[U]): The iterables to chain on.

**Returns:**\
Itr[T | U]: A new iterator yielding items from all the iterables.

**Example:**

```python
>>> Itr([1, 2]).chain([3], (4, 5)).collect()
(1, 2, 3, 4, 5)
```

### `chunk_by`

```python
chunk_by(self, grouper: Callable[[T], U]) -> Itr[tuple[U, tuple[T, ...]]]
```

Group *consecutive* elements that share the same key, lazily.

Unlike `groupby`, the input is not sorted, so only adjacent runs are grouped (mirroring `itertools.groupby` and
Rust's `chunk_by`). This preserves order and works on infinite iterators.

**Args:**\
grouper (Callable[[T], U]): The key function applied to each element.

**Returns:**\
Itr[tuple[U, tuple[T, ...]]]: An iterator over (key, group) pairs, where each group is a tuple of the\
consecutive elements sharing that key.

**Example:**

```python
>>> Itr([1, 1, 2, 3, 3, 1]).chunk_by(lambda x: x).map(lambda kv: kv[0]).collect()
(1, 2, 3, 1)
```

### `collect`

```python
collect(self, container: type[tuple[T, ...]] = tuple) -> tuple[T, ...]
collect(self, container: type[list[T]]) -> list[T]
collect(self, container: type[set[T]]) -> set[T]
collect(self, container: type[dict[K, V]]) -> dict[K, V]
```

Collect all remaining items from the iterator into a container (tuple by default). NB Consumes the iterator.

**Args:**\
container (type[tuple] | type[list] | type[set] | type[dict]): The container type. Defaults to tuple. A\
dict requires the items to be (key, value) pairs.

**Returns:**\
tuple[T, ...] | list[T] | set[T] | dict[K, V]: The remaining items, in the given container type.

**Example:**

```python
>>> Itr("abc").collect()
('a', 'b', 'c')
>>> Itr([1, 2, 1]).collect(set)
{1, 2}
>>> Itr(["a", "b"]).enumerate().collect(dict)
{0: 'a', 1: 'b'}
```

### `combinations`

```python
combinations(self, n: Literal[2]) -> Itr[tuple[T, T]]
combinations(self, n: int) -> Itr[tuple[T, ...]]
```

Yield every selection of `n` items from the iterator, in input order (like `itertools.combinations`).

Items are distinguished by position, not value, so repeated values give repeated combinations. Each tuple keeps
the input order, so `combinations(2)` gives each unordered pair once, where `product` would give it twice. The
whole input is read and stored when the first combination is requested, so do not use it on an infinite
iterator.

**Args:**\
n (int): The number of items in each combination. Must not be negative.

**Returns:**\
Itr[tuple[T, ...]]: An iterator over the combinations, in lexicographic order of input position.

**Raises:**\
ValueError: If `n` is negative.

**Example:**

```python
>>> Itr("abcd").combinations(2).collect()
(('a', 'b'), ('a', 'c'), ('a', 'd'), ('b', 'c'), ('b', 'd'), ('c', 'd'))
>>> Itr(range(5)).combinations(3).count()
10
```

### `compress`

```python
compress(self, selectors: Iterable[object]) -> Itr[T]
```

Yield only the items whose corresponding selector is truthy (like `itertools.compress`).

Stops when either the iterator or the selectors are exhausted.

**Args:**\
selectors (Iterable[object]): Values whose truthiness decides whether the item in the same position is kept.

**Returns:**\
Itr[T]: An iterator over the selected items.

**Example:**

```python
>>> Itr("abcde").compress([1, 0, 1, 0, 1]).collect()
('a', 'c', 'e')
```

### `consume`

```python
consume(self) -> None
```

Exhaust the iterator, discarding the items. Useful when only the side effects are required (see `inspect`).

Do not use on an open-ended iterator.

**Example:**

```python
>>> seen = []
>>> Itr([1, 2, 3]).inspect(seen.append).consume()
>>> seen
[1, 2, 3]
```

### `copy`

```python
copy(self) -> Itr[T]
```

Splits the iterator at its *current state* into two independent iterators.

**Returns:**\
Itr[T]: A new Itr instance wrapping one copy of the original iterator.

**Example:**

```python
>>> a = Itr([1, 2, 3])
>>> b = a.copy()
>>> a.collect(), b.collect()
((1, 2, 3), (1, 2, 3))
```

### `count`

```python
count(self) -> int
```

Count the number of remaining items in the iterator. NB Consumes the iterator.

**Returns:**\
int: The number of remaining items.

**Example:**

```python
>>> Itr("hello").count()
5
```

### `cycle`

```python
cycle(self) -> Itr[T]
```

Returns a new iterator that cycles indefinitely over the elements of the current iterator.

**Returns:**\
Itr[T]: An iterator that repeats the elements of the original iterator endlessly.

**Example:**

```python
>>> itr = Itr([1, 2, 3])
>>> cycler = itr.cycle()
>>> cycler.take(5).collect()
(1, 2, 3, 1, 2)
```

### `dedup`

```python
dedup(self) -> Itr[T]
```

Lazily remove *consecutive* duplicate items, keeping the first of each run (like Rust's `dedup`).

Only adjacent duplicates are removed, so the result may still contain repeated values if they are not
contiguous. Items are compared by equality and do not need to be hashable. Works on infinite iterators.

**Returns:**\
Itr[T]: An iterator over the items with consecutive duplicates removed.

**Example:**

```python
>>> Itr([1, 1, 2, 2, 2, 3, 1]).dedup().collect()
(1, 2, 3, 1)
```

### `dedup_with_count`

```python
dedup_with_count(self) -> Itr[tuple[T, int]]
```

Lazily collapse each *consecutive* run of equal items into a (item, count) pair (run-length encoding).

The lazy, positional counterpart to `value_counts`: this counts adjacent runs and preserves order (so the
same item may appear more than once), where `value_counts` counts occurrences over the whole iterator and is
eager. Items are compared by equality and do not need to be hashable. Works on infinite iterators, provided
no individual run is infinite.

**Returns:**\
Itr[tuple[T, int]]: An iterator of (item, run length) pairs.

**Example:**

```python
>>> Itr([4, 4, 2, 3, 3, 1]).dedup_with_count().collect()
((4, 2), (2, 1), (3, 2), (1, 1))
```

### `enumerate`

```python
enumerate(self, *, start: int = 0) -> Itr[tuple[int, T]]
```

Yield pairs of (index, item) for each item in the iterator, where index starts at 0 or the value provided.

**Args:**\
start (int): The index of the first item. Defaults to 0.

**Returns:**\
Itr[tuple[int, T]]: An iterator of (index, item) pairs.

**Example:**

```python
>>> Itr("ab").enumerate(start=1).collect()
((1, 'a'), (2, 'b'))
```

### `eq`

```python
eq(self, other: Iterable[Any]) -> bool
```

Compare the remaining items with another iterable, element by element (like Rust's `Iterator::eq`).

Returns True only if both yield equal items in the same order and have the same length. Comparison
short-circuits at the first difference, so unlike `tuple(a) == tuple(b)` neither side is fully materialised.
NB This consumes as much of the iterator as it needs to. Note that `Itr` does not define `__eq__`, so `==`
compares identity, not contents.

**Args:**\
other (Iterable[Any]): The iterable to compare against.

**Returns:**\
bool: True if the sequences are element-wise equal.

**Example:**

```python
>>> Itr([1, 2, 3]).eq([1, 2, 3])
True
>>> Itr([1, 2, 3]).eq([1, 2])
False
```

### `filter`

```python
filter(self, predicate: Predicate[T]) -> Itr[T]
```

Yield only items that satisfy the predicate.

**Args:**\
predicate (Callable[[T], bool]): A function to test each element.

**Returns:**\
Itr[T]: An iterator of filtered items.

**Example:**

```python
>>> Itr(range(10)).filter(lambda x: x % 3 == 0).collect()
(0, 3, 6, 9)
```

### `filter_map`

```python
filter_map(self, mapper: Callable[[T], U | None]) -> Itr[U]
```

Map each item, keeping only the results that are not None (like Rust's `Iterator::filter_map`).

Equivalent to `map(mapper).filter(lambda x: x is not None)`, but typed as `Itr[U]` rather than
`Itr[U | None]`. Only None is dropped: other falsy results such as 0 or "" are kept.

**Args:**\
mapper (Callable[[T], U | None]): A function mapping each item to a result, or None to drop it.

**Returns:**\
Itr[U]: An iterator over the non-None results.

**Example:**

```python
>>> Itr(["1", "x", "0"]).filter_map(lambda s: int(s) if s.isdigit() else None).collect()
(1, 0)
```

### `find`

```python
find(self, predicate: Predicate[T]) -> T | None
```

Return the first item in the iterator that satisfies the predicate, or None if not found.

**Args:**\
predicate (Callable[[T], bool]): A function to test each element.

**Returns:**\
T | None: The first matching item, or None.

**Example:**

```python
>>> Itr([1, 4, 9, 16]).find(lambda x: x > 5)
9
>>> Itr([1, 2]).find(lambda x: x > 5) is None
True
```

### `find_map`

```python
find_map(self, mapper: Callable[[T], U | None]) -> U | None
```

Return the first result of the mapper that is not None, or None if there is none.

Like Rust's `Iterator::find_map`.

Equivalent to `filter_map(mapper).next()`, except that it returns None rather than raising when there is no
result. Short-circuits at the first result.

**Args:**\
mapper (Callable[[T], U | None]): A function mapping each item to a result, or None to skip it.

**Returns:**\
U | None: The first non-None result, or None.

**Example:**

```python
>>> Itr(["a", "12", "3"]).find_map(lambda s: int(s) if s.isdigit() else None)
12
```

### `flat_map`

```python
flat_map(self, mapper: Callable[[T], Iterable[U]]) -> Itr[U]
```

Map each item to an iterable, then flatten one level.

**Args:**\
mapper (Callable[[T], Iterable[U]]): A function mapping each item to an iterable.

**Returns:**\
Itr[U]: An iterator over the mapped and flattened items.

**Example:**

```python
>>> Itr([1, 2, 3]).flat_map(lambda x: [x] * x).collect()
(1, 2, 2, 3, 3, 3)
```

### `flatten`

```python
flatten(self: Iterable[Iterable[U]]) -> Itr[U]
flatten(self) -> Itr[Any]
```

Flatten one level of nesting in the iterator. Each item must itself be iterable.

The element type is kept whenever the items are typed as iterables: flattening an `Itr[list[int]]` gives an
`Itr[int]`. Other item types give an `Itr[Any]`.

**Returns:**\
Itr: An iterator over the flattened items.

**Example:**

```python
>>> Itr([[1, 2], (3,), "ab"]).flatten().collect()
(1, 2, 3, 'a', 'b')
```

### `fold`

```python
fold(self, init: U, func: Callable[[U, T], U]) -> U
```

Reduce the iterator to a single value using a function and an initial value.

**Args:**\
init (U): The initial value.\
func (Callable[[U, T], U]): The function to combine values.

**Returns:**\
U: The final reduced value.

**Example:**

```python
>>> Itr([1, 2, 3]).fold("", lambda acc, x: acc + str(x))
'123'
```

### `for_each`

```python
for_each(self, func: Callable[[T], None]) -> None
```

Apply a function to each item in the iterator.

**Args:**\
func (Callable[[T], None]): The function to apply.

**Example:**

```python
>>> Itr(["a", "b"]).for_each(print)
a
b
```

### `groupby`

```python
groupby(self, grouper: Callable[[T], U], *, sort: bool = True) -> Itr[tuple[U, tuple[T,...]]]
```

Sort and then group an iterable by the supplied key function.

Note the following differences from itertools:

- The iterable is pre-sorted because itertools.groupby only works correctly on sorted sequences
- The resulting groupby objects are realised into tuples

Because the input is sorted, this method is **eager**: it consumes and materialises the whole iterator
immediately (so it must not be used on an infinite iterator), the output is ordered by key, and the keys must be
mutually orderable. For lazy, order-preserving grouping of consecutive runs, see `chunk_by`.

Semantically this is equivalent to pandas' `groupby`: all items sharing a key are collected into a single group
regardless of their position, and `None` keys are not dropped. By default (`sort=True`) groups are emitted in
sorted-key order, which requires mutually-orderable keys. With `sort=False` they are emitted in order of each
key's first appearance, and the keys need only be hashable. Either way, the items within each group keep
their original relative order.

**Args:**\
grouper (Callable[[T], U]): The key function applied to each element.\
sort (bool): If True (the default), order the groups by key; otherwise by first appearance.

**Returns:**\
Itr[tuple[U, tuple[T,...]]]: An iterator over the keys and tuples of values

**Example:**

```python
>>> Itr(["bb", "a", "ccc", "dd"]).groupby(len).collect()
((1, ('a',)), (2, ('bb', 'dd')), (3, ('ccc',)))
>>> Itr(["bb", "a", "ccc", "dd"]).groupby(len, sort=False).collect()
((2, ('bb', 'dd')), (1, ('a',)), (3, ('ccc',)))
```

### `inspect`

```python
inspect(self, func: Callable[[T], None]) -> Itr[T]
```

Applies a function to each item in the iterator for side effects, yielding the original items unchanged.

Useful for debugging.

**Args:**\
func (Callable[[T], None]): A function to apply to each item for side effects.

**Returns:**\
Itr[T]: An iterator yielding the original items after applying the function.

**Example:**

```python
>>> Itr([1, 2, 3]).inspect(print).consume()
1
2
3
>>>
```

### `interleave`

```python
interleave(self, *others: Iterable[U]) -> Itr[T | U]
```

Interleaves elements from this iterator with elements from one or more other iterables (round-robin).

Takes one from each in turn. Exhausted inputs are skipped, so the remaining elements of the longer ones are
yielded in order.

**Args:**\
*others (Iterable[U]): The iterables to interleave with.

**Returns:**\
Itr[T | U]: A new iterator yielding elements from self and the others in turn.

**Example:**

```python
>>> Itr([1, 3, 5]).interleave([2, 4, 6]).collect()
(1, 2, 3, 4, 5, 6)
>>> Itr([1, 3, 5, 7]).interleave([2, 4]).collect()
(1, 2, 3, 4, 5, 7)
>>> Itr([1, 4, 7]).interleave([2, 5], [3]).collect()
(1, 2, 3, 4, 5, 7)
```

### `intersperse`

```python
intersperse(self, item: U) -> Itr[T | U]
```

Yield items from the iterator, inserting the given item between each pair of items.

**Args:**\
item (U): The item to intersperse.

**Returns:**\
Itr[T | U]: An iterator with the item interspersed.

**Example:**

```python
>>> Itr("abc").intersperse("-").collect()
('a', '-', 'b', '-', 'c')
```

### `is_sorted`

```python
is_sorted(self, key: Callable[[T], Any] | None = None, *, reverse: bool = False) -> bool
```

Check whether the remaining items are in sorted order (like Rust's `Iterator::is_sorted`).

Order is non-strict, so runs of equal items are sorted. An empty or single-item iterator is sorted. The
check short-circuits at the first item out of order, but NB it consumes the iterator either way.

**Args:**\
key (Callable[[T], Any] | None): Applied to each item before comparison, as in `sorted_by` (covering\
Rust's `is_sorted_by_key`). Defaults to comparing the items themselves.\
reverse (bool): If True, check for descending rather than ascending order.

**Returns:**\
bool: True if the items are in the expected order.

**Example:**

```python
>>> Itr([1, 2, 2, 3]).is_sorted()
True
>>> Itr(["ccc", "bb", "a"]).is_sorted(len, reverse=True)
True
```

### `iterate`

```python
iterate(init: U, func: Callable[[U], U]) -> Itr[U]
```

Construct an infinite iterator by repeatedly applying a function: init, func(init), func(func(init)), ...

This is a static method, called as `Itr.iterate(init, func)`. The first item is `init` itself, and `func` is
only called when the item it computes is requested. Use `successors` if the sequence can end.

**Args:**\
init (U): The first item.\
func (Callable[[U], U]): Computes each item from the previous one.

**Returns:**\
Itr[U]: An infinite iterator over the successive values.

**Example:**

```python
>>> Itr.iterate(1, lambda x: x * 2).take(5).collect()
(1, 2, 4, 8, 16)
>>> Itr.iterate(100, lambda x: x // 2).find(lambda x: x < 10)
6
```

### `join`

```python
join(self: Itr[str], separator: str = '') -> str
```

Concatenate the (string) items into a single string, separated by `separator`.

NB Consumes the iterator.

**Args:**\
separator (str, optional): Inserted between consecutive items. Defaults to "".

**Returns:**\
str: The joined string.

**Example:**

```python
>>> Itr("abc").rev().join()
'cba'
>>> Itr(["x", "y", "z"]).join(", ")
'x, y, z'
```

### `last`

```python
last(self) -> T
```

Return the last item from the iterator. Do not use on an open-ended Iterable.

**Returns:**\
T: The last item.

**Raises:**\
ValueError: If the iterator is empty.

**Example:**

```python
>>> Itr(range(5)).last()
4
```

### `map`

```python
map(self, mapper: Callable[[T], U]) -> Itr[U]
```

Map each item in the iterator using the given function.

**Args:**\
mapper (Callable[[T], U]): The function to apply.

**Returns:**\
Itr[U]: An iterator of mapped items.

**Example:**

```python
>>> Itr([1, 2, 3]).map(str).collect()
('1', '2', '3')
```

### `map_dict`

```python
map_dict(self, mapper: dict[T, U]) -> Itr[U]
```

Map each item in the iterator using the given dictionary (supports defaultdict).

**Args:**\
mapper (dict[T, U]): The lookup to apply.

**Returns:**\
Itr[U]: An iterator of mapped items.

**Example:**

```python
>>> Itr("aba").map_dict({"a": 1, "b": 2}).collect()
(1, 2, 1)
```

### `map_while`

```python
map_while(self, predicate: Predicate[T], mapper: Callable[[T], U]) -> Itr[U]
```

Map each item in the iterator using the given function, while the predicate remains True.

**Args:**\
predicate (Callable[[T], bool]): A function that takes an item and returns True to continue taking items, or False to stop.\
mapper (Callable[[T], U]): The function to apply.

**Returns:**\
Itr[U]: An iterator of mapped items.

**Example:**

```python
>>> Itr([1, 2, 3, 4, 1]).map_while(lambda x: x < 3, lambda x: x * 10).collect()
(10, 20)
```

### `max`

```python
max(self, key: Callable[[T], Any] | None = None) -> T
max(self, key: Callable[[T], Any] | None = None, *, default: D) -> T | D
```

Return the maximum element from the iterator, optionally using a key function.

**Args:**\
key (Callable[[T], Any] | None, optional): A function to extract a comparison key from each element.\
Defaults to None.\
default (D, optional): The value to return if the iterator is empty (may be None). Raises if not given.

**Returns:**\
T | D: The maximum element in the iterator, or `default` if it is empty.

**Raises:**\
ValueError: If the iterator is empty and no default is given.

**Example:**

```python
>>> Itr([3, 1, 4, 1, 5]).max()
5
>>> Itr(["bb", "a", "ccc"]).max(len)
'ccc'
>>> Itr[int]([]).max(default=0)
0
```

### `min`

```python
min(self, key: Callable[[T], Any] | None = None) -> T
min(self, key: Callable[[T], Any] | None = None, *, default: D) -> T | D
```

Return the minimum element from the iterator, optionally using a key function.

**Args:**\
key (Callable[[T], Any] | None, optional): A function to extract a comparison key from each element.\
Defaults to None.\
default (D, optional): The value to return if the iterator is empty (may be None). Raises if not given.

**Returns:**\
T | D: The minimum element in the iterator, or `default` if it is empty.

**Raises:**\
ValueError: If the iterator is empty and no default is given.

**Example:**

```python
>>> Itr([3, 1, 4, 1, 5]).min()
1
>>> Itr(["bb", "a", "ccc"]).min(len)
'a'
>>> Itr[int]([]).min(default=0)
0
```

### `min_max`

```python
min_max(self, key: Callable[[T], Any] | None = None) -> tuple[T, T]
min_max(self, key: Callable[[T], Any] | None = None, *, default: D) -> tuple[T, T] | D
```

Return the minimum and maximum elements in a single pass, optionally using a key function.

Ties resolve as for the `min` and `max` builtins: the first minimal and the first maximal element are returned.
NB Consumes the iterator.

**Args:**\
key (Callable[[T], Any] | None, optional): A function to extract a comparison key from each element.\
Defaults to comparing the elements themselves.\
default (D, optional): The value to return if the iterator is empty (may be None). Raises if not given.

**Returns:**\
tuple[T, T] | D: The (minimum, maximum) elements, or `default` if the iterator is empty.

**Raises:**\
ValueError: If the iterator is empty and no default is given.

**Example:**

```python
>>> Itr([3, 1, 4, 1, 5]).min_max()
(1, 5)
>>> Itr(["bb", "a", "ccc", "dd"]).min_max(len)
('a', 'ccc')
>>> Itr[int]([]).min_max(default=(0, 0))
(0, 0)
```

### `next`

```python
next(self) -> T
```

Return the next item from the iterator, if available. Otherwise raises StopIteration.

**Returns:**\
T: The next item.

**Example:**

```python
>>> it = Itr([1, 2])
>>> it.next()
1
>>> it.collect()
(2,)
```

### `next_chunk`

```python
next_chunk(self, n: int) -> tuple[T, ...]
```

Return a tuple of the next n items from the iterator.

**Args:**\
n (int): The number of items to yield.

**Returns:**\
tuple[T, ...]: The next n items (or fewer if the iterator is exhausted).

**Example:**

```python
>>> it = Itr(range(5))
>>> it.next_chunk(2)
(0, 1)
>>> it.collect()
(2, 3, 4)
```

### `next_if`

```python
next_if(self, predicate: Predicate[T]) -> T | None
```

Consume and return the next item only if it satisfies the predicate (like Rust's `Peekable::next_if`).

If the next item fails the predicate it is left in place (retrievable by a subsequent `next` or `peek`),
and None is returned. None is also returned if the iterator is exhausted.

**Args:**\
predicate (Callable[[T], bool]): A function to test the next item.

**Returns:**\
T | None: The next item if it satisfies the predicate, otherwise None.

**Example:**

```python
>>> it = Itr([1, 2, 3])
>>> it.next_if(lambda x: x < 3)
1
>>> it.next_if(lambda x: x < 3)
2
>>> it.next_if(lambda x: x < 3) is None
True
>>> it.next()
3
```

### `nth`

```python
nth(self, n: int) -> T
```

Return the n-th item (0-based) from the iterator, consuming the preceding items.

This matches Rust's ``Iterator::nth`` and Python's 0-based indexing conventions: ``nth(0)`` returns the first
item, ``nth(1)`` the second, and so on.

**Args:**\
n (int): The index (0-based) of the item to return.

**Returns:**\
T: The n-th item.

**Raises:**\
ValueError: if n < 0\
IndexError: if the iterator has fewer than n + 1 items (as when indexing a sequence past its end).

**Example:**

```python
>>> Itr("abc").nth(1)
'b'
```

### `pairwise`

```python
pairwise(self) -> Itr[tuple[T, T]]
```

Returns an iterator that yields consecutive pairs of elements from the iterable.

**Returns:**\
Itr[tuple[T, T]]: An iterator over consecutive pairs from the original iterable.

**Example:**

```python
>>> Itr([1, 2, 3, 4]).pairwise().collect()
((1, 2), (2, 3), (3, 4))
```

### `partition`

```python
partition(self, predicate: Predicate[T]) -> tuple[Itr[T], Itr[T]]
```

Splits the elements of the iterator into two separate iterators based on a predicate.

**Args:**\
predicate (Callable[[T], bool]): A function that takes an element and returns True or False.

**Returns:**\
tuple[Itr[T], Itr[T]]: A tuple containing two iterators:
- The first iterator yields elements for which the predicate returns True.
- The second iterator yields elements for which the predicate returns False.

Both iterators are lazy and share the source, and the predicate is called exactly once per item. Items destined
for one iterator are buffered while the other is being consumed, so memory can grow if one side lags far behind
(as with `tee`).

**Example:**

```python
>>> even, odd = Itr(range(6)).partition(lambda x: x % 2 == 0)
>>> even.collect(), odd.collect()
((0, 2, 4), (1, 3, 5))
```

### `peek`

```python
peek(self) -> T
```

Returns the next element in the sequence without advancing the iterator.

**Returns:**\
T: The next element in the sequence.

**Raises:**\
ValueError: If the iterator is exhausted.

**Note:**\
This method copies the iterator to avoid modifying the original iterator's state. The copy is cheap\
even for repeated peeks: `itertools.tee` re-tees an already-teed iterator without adding a layer.

**Example:**

```python
>>> it = Itr([1, 2])
>>> it.peek(), it.peek()
(1, 1)
>>> it.next()
1
>>> it.peek()
2
```

### `permutations`

```python
permutations(self, n: Literal[2]) -> Itr[tuple[T, T]]
permutations(self, n: int | None = None) -> Itr[tuple[T, ...]]
```

Yield every ordered arrangement of `n` items drawn from the iterator (like `itertools.permutations`).

Items are distinguished by position, not value, so repeated values give repeated permutations. The whole input
is read and stored when the first permutation is requested, so do not use it on an infinite iterator.

**Args:**\
n (int | None): The length of each permutation. Defaults to the length of the input. Must not be negative.

**Returns:**\
Itr[tuple[T, ...]]: An iterator over the permutations, in lexicographic order of input position.

**Raises:**\
ValueError: If `n` is negative.

**Example:**

```python
>>> Itr("abc").permutations(2).collect()
(('a', 'b'), ('a', 'c'), ('b', 'a'), ('b', 'c'), ('c', 'a'), ('c', 'b'))
>>> Itr([1, 2, 3]).permutations().map(sum).collect(set)
{6}
```

### `pick`

```python
pick(self: Itr[tuple[U, V]], index: Literal[0, -2], /) -> Itr[U]
pick(self: Itr[tuple[U, V]], index: Literal[1, -1], /) -> Itr[V]
pick(self: Itr[tuple[U, ...]], index: int, /) -> Itr[U]
pick(self: Itr[list[U]], index: int, /) -> Itr[U]
pick(self: Itr[str], index: int, /) -> Itr[str]
pick(self: Itr[dict[K, V]], index: K, /) -> Itr[V]
pick(self, index: Any, /) -> Itr[Any]
```

Extracts the element at `index` from each item, which may be a sequence (e.g. a tuple) or a mapping.

Equivalent to `map(operator.itemgetter(index))`. Unlike `unzip`, this does not tee the iterator.

**Args:**\
index: The position (sequences, negative indices allowed) or key (mappings) to extract.

**Returns:**\
Itr: An iterator over the extracted elements.

**Raises:**\
IndexError | KeyError: (when iterated) if an item has no such index or key.

**Example:**

```python
>>> Itr("abracadabra").value_counts().pick(0).collect()
('a', 'b', 'r', 'c', 'd')
>>> Itr([(1, "x", True), (2, "y", False)]).pick(-1).collect()
(True, False)
>>> Itr([{"name": "a", "n": 1}, {"name": "b", "n": 2}]).pick("name").collect()
('a', 'b')
```

### `position`

```python
position(self, predicate: Predicate[T]) -> int | None
```

Returns the index of the first element that satisfies the given predicate, or None if there is none.

Like Rust's `Iterator::position`. The index counts from the iterator's current position.

**Args:**\
predicate (Callable[[T], bool]): A function that takes an element and returns True if the element matches the condition.

**Returns:**\
int | None: The index of the first matching element, or None.

**Example:**

```python
>>> Itr("abc").position(lambda c: c == "b")
1
>>> Itr("abc").position(lambda c: c == "z") is None
True
```

### `prod`

```python
prod(self, start: T | int = 1) -> T
```

Return the product of `start` and all items in the iterator (so `start` if empty). NB Consumes the iterator.

The items must support multiplication (e.g. numbers).

**Args:**\
start (T | int): The initial value, multiplied by each item in turn. Defaults to 1.

**Returns:**\
T: The product of all items.

**Example:**

```python
>>> Itr([2, 3, 4]).prod()
24
>>> Itr([2, 3]).prod(10)
60
```

### `product`

```python
product(self, other: Iterable[U]) -> Itr[tuple[T, U]]
```

Creates a new iterator over the cartesian product of self and the other iterator.

Nothing is read until the first pair is requested. `other` is then read and stored in full, but self is read
one item at a time, so self may be infinite as long as `other` is finite.

**Args:**\
other (Iterable[U]): Another iterable.

**Returns:**\
Itr[tuple[T, U]]: Iterator of 2-tuples with elements from each input iterator.

**Example:**

```python
>>> Itr("ab").product([1, 2]).collect()
(('a', 1), ('a', 2), ('b', 1), ('b', 2))
>>> Itr.iterate(0, lambda x: x + 1).product("xy").take(3).collect()
((0, 'x'), (0, 'y'), (1, 'x'))
```

### `reduce`

```python
reduce(self, func: Callable[[T, T], T]) -> T
```

Reduce the iterator to a single value using a function, taking the first item as the initial value.

**Args:**\
func (Callable[[T, T], T]): The function to combine values.

**Returns:**\
T: The final reduced value.

**Raises:**\
TypeError: If the iterator is empty, as with `functools.reduce` (use `fold` to supply an initial value\
instead).

**Example:**

```python
>>> Itr([3, 1, 4]).reduce(max)
4
```

### `repeat`

```python
repeat(self, n: int) -> Itr[T]
```

Returns a new iterator that repeats the elements of the current iterator `n` times.

**Args:**\
n (int): The number of times to repeat the elements.

**Returns:**\
Itr[T]: An iterator yielding the elements of the original iterator repeated `n` times.

**Note:**\
This implementation creates `n` independent iterators using `itertools.tee`, which may be inefficient for large `n` or large input iterators.

**Example:**

```python
>>> Itr([1, 2]).repeat(3).collect()
(1, 2, 1, 2, 1, 2)
```

### `rev`

```python
rev(self) -> Itr[T]
```

Return a reversed iterator over the remaining items (materializes the sequence).

**Returns:**\
Itr[T]: A reversed iterator.

**Example:**

```python
>>> Itr([1, 2, 3]).rev().collect()
(3, 2, 1)
```

### `rolling`

```python
rolling(self, n: int) -> Itr[tuple[T, ...]]
```

Yield overlapping windows of `n` consecutive items (a generalisation of `pairwise`).

Windows are always exactly `n` long, so an input shorter than `n` yields nothing. Implemented with `n`
staggered `itertools.tee` copies of the iterator, so it stays lazy.

**Args:**\
n (int): The window size. Must be at least 1.

**Returns:**\
Itr[tuple[T, ...]]: An iterator over the windows.

**Raises:**\
ValueError: If `n` is less than 1.

**Example:**

```python
>>> Itr(range(5)).rolling(3).collect()
((0, 1, 2), (1, 2, 3), (2, 3, 4))
```

### `scan`

```python
scan(self, init: S, func: Callable[[S, T], tuple[S, U] | None]) -> Itr[U]
```

Lazily map items through a running state, optionally stopping early (like Rust's `Iterator::scan`).

`func` receives the current state and the next item, and returns either a `(new_state, output)` pair or
None to stop iterating. This generalises `accumulate`: the state need not be the same type as the items,
and iteration can terminate on a condition. Yielding None as an *output* is unambiguous, since the halt
signal is the entire return value rather than the output value.

**Args:**\
init (S): The initial state.\
func (Callable[[S, T], tuple[S, U] | None]): Maps (state, item) to (new state, output), or None to stop.

**Returns:**\
Itr[U]: An iterator over the outputs.

**Example:**

```python
>>> Itr([1, 2, 3, 4]).scan(0, lambda total, x: (total + x, total + x)).collect()
(1, 3, 6, 10)
>>> Itr([1, 2, 3, 4]).scan(0, lambda total, x: None if total + x > 5 else (total + x, total + x)).collect()
(1, 3)
```

### `skip`

```python
skip(self, n: int) -> Itr[T]
```

Skip the next n items in the iterator.

**Args:**\
n (int): The number of items to skip.

**Returns:**\
Itr[T]: An iterator over the remaining items.

**Example:**

```python
>>> Itr(range(5)).skip(2).collect()
(2, 3, 4)
```

### `skip_while`

```python
skip_while(self, predicate: Predicate[T]) -> Itr[T]
```

Skip items in the iterator as long as the predicate is true.

**Args:**\
predicate (Callable[[T], bool]): A function to test each element.

**Returns:**\
Itr[T]: An iterator over the remaining items once the predicate first fails.

**Example:**

```python
>>> Itr([1, 2, 5, 1]).skip_while(lambda x: x < 3).collect()
(5, 1)
```

### `sorted_by`

```python
sorted_by(self, key: Callable[[T], Any] | None = None, *, reverse: bool = False) -> Itr[T]
```

Return an iterator over the items sorted by the given key function, or by the items themselves if no key.

This method is **eager**: it consumes and materialises the whole iterator immediately (so it must not be
used on an infinite iterator). The sort is stable: items that compare equal retain their relative order.

**Args:**\
key (Callable[[T], Any] | None): A function to extract a comparison key from each item. Defaults to\
comparing the items themselves.\
reverse (bool): If True, sort in descending order. Defaults to False.

**Returns:**\
Itr[T]: An iterator over the sorted items.

**Example:**

```python
>>> Itr(["ccc", "a", "bb"]).sorted_by(len).collect()
('a', 'bb', 'ccc')
>>> Itr([3, 1, 2]).sorted_by(reverse=True).collect()
(3, 2, 1)
```

### `starfilter`

```python
starfilter(self, predicate: Callable[..., bool]) -> Itr[T]
```

Yield only the items that satisfy the predicate, unpacking each item as the predicate's arguments.

The filtering counterpart of `starmap`. The items themselves are yielded unchanged.

**Args:**\
predicate (Callable[..., bool]): A function to test each element. Each element is expected to be an\
iterable of arguments for the function.

**Returns:**\
Itr[T]: An iterator of the items for which `predicate(*item)` is truthy.

**Example:**

```python
>>> Itr([(1, 2), (4, 3), (5, 6)]).starfilter(lambda x, y: x < y).collect()
((1, 2), (5, 6))
```

### `starmap`

```python
starmap(self, func: Callable[..., U]) -> Itr[U]
```

Applies a function to the elements of the iterator, unpacking the elements as arguments.

**Args:**\
func (Callable[[T], U]): A function to apply to each element. Each element is expected to be an iterable of arguments for the function.

**Returns:**\
Itr[U]: A new iterator with the results of applying the function to each unpacked element.

**Example:**

```python
>>> itr = Itr([(1, 2), (3, 4)])
>>> list(itr.starmap(lambda x, y: x + y))
[3, 7]
```

### `step_by`

```python
step_by(self, n: int) -> Itr[T]
```

Yield every n-th item from the iterator.

**Args:**\
n (int): The step size.

**Returns:**\
Itr[T]: An iterator yielding every n-th item.

**Example:**

```python
>>> Itr(range(10)).step_by(3).collect()
(0, 3, 6, 9)
```

### `successors`

```python
successors(init: U | None, func: Callable[[U], U | None]) -> Itr[U]
```

Construct an iterator by repeatedly applying a function until it returns None (like Rust's `successors`).

This is a static method, called as `Itr.successors(init, func)`. The first item is `init` itself, and `func` is
only called when the item it computes is requested. None marks the end and is never yielded, so the iterator is
empty if `init` is None. Use `iterate` if the sequence never ends, or if None is a valid item.

**Args:**\
init (U | None): The first item, or None for an empty iterator.\
func (Callable[[U], U | None]): Computes each item from the previous one, or returns None to stop.

**Returns:**\
Itr[U]: An iterator over the successive values.

**Example:**

```python
>>> Itr.successors(100, lambda x: x // 2 or None).collect()
(100, 50, 25, 12, 6, 3, 1)
```

### `sum`

```python
sum(self, start: T | int = 0) -> T
```

Return the sum of `start` and all items in the iterator (so `start` if empty). NB Consumes the iterator.

The items must support addition with `start`: with the default of 0 that means numbers. Pass e.g. `start=[]` to
concatenate lists (as with the `sum` builtin, strings are rejected: use `"".join` instead).

**Args:**\
start (T | int): The initial value, to which each item is added in turn. Defaults to 0.

**Returns:**\
T: The sum of all items.

**Example:**

```python
>>> Itr([1, 2, 3]).sum()
6
>>> Itr([[1], [2, 3]]).sum([])
[1, 2, 3]
```

### `take`

```python
take(self, n: int) -> Itr[T]
```

Return an iterator over the next n items from the iterator.

**Args:**\
n (int): The number of items to take.

**Returns:**\
Itr[T]: An iterator over the next n items.

**Example:**

```python
>>> Itr(range(100)).take(3).collect()
(0, 1, 2)
```

### `take_last`

```python
take_last(self, n: int) -> Itr[T]
```

Return an iterator over the last n items (or all of them, if there are fewer than n).

This method is **eager**: it consumes the whole iterator immediately to find its end (so it must not be used on
an infinite iterator), but only ever holds n items in memory.

**Args:**\
n (int): The number of items to keep.

**Returns:**\
Itr[T]: An iterator over the last n items.

**Raises:**\
ValueError: if n < 0

**Example:**

```python
>>> Itr(range(10)).take_last(3).collect()
(7, 8, 9)
```

### `take_while`

```python
take_while(self, predicate: Predicate[T]) -> Itr[T]
```

Yield items from the iterator as long as the given predicate is true.

**Args:**\
predicate (Callable[[T], bool]): A function that takes an item and returns True to continue taking items, or False to stop.

**Returns:**\
Itr[T]: A new Itr yielding items while the predicate is true.

**Example:**

```python
>>> Itr([1, 2, 5, 1]).take_while(lambda x: x < 3).collect()
(1, 2)
```

### `tee`

```python
tee(self, n: int = 2) -> tuple[Itr[T], ...]
```

Create multiple independent Itr wrappers that iterate over the same underlying iterator.

NB Consuming any of the returned iterators will consume the original iterator.

This method calls itertools.tee on the wrapped iterator and returns a tuple of Itr
objects, each wrapping one of the tee'd iterators. Each returned Itr yields the same
sequence of items and can be consumed independently of the others.

**Args:**\
n (int, optional): Number of independent iterators to create (default: 2). Must be >= 1.

**Returns:**\
tuple[Itr[T], ...]: Tuple of length `n` containing the newly created Itr objects.

**Raises:**\
ValueError: If `n` is less than 1.

**Note:**
- The implementation uses itertools.tee; the tee'd iterators share internal buffers\
that store items produced by the original iterator until all tees have consumed them.\
If one or more returned iterators lag behind the others, buffered items will be\
retained and memory usage can grow.
- After calling this method, avoid consuming the original wrapped iterator\
directly; use the returned Itr objects to prevent surprising interactions with the\
shared buffer.
- Creating the tees is inexpensive, but the memory characteristics depend on how the\
resulting iterators are consumed relative to each other.

**Example:**

```python
>>> i = Itr(range(3))
>>> a, b = i.tee(2)
>>> list(a)
[0, 1, 2]
>>> list(b)
[0, 1, 2]
```

### `unique`

```python
unique(self, key: Callable[[T], Any] | None = None) -> Itr[T]
```

Lazily drop items that have been seen before, keeping the first occurrence of each and preserving order.

Unlike `dedup`, duplicates need not be adjacent; unlike `collect(set)`, order is preserved and it works on an
infinite iterator. The seen items (or their keys) are held in a set, so they must be hashable, and memory
grows with the number of distinct values.

**Args:**\
key (Callable[[T], Any] | None): Applied to each item to decide uniqueness. Defaults to the item itself.

**Returns:**\
Itr[T]: An iterator over the first occurrence of each distinct item (or key).

**Example:**

```python
>>> Itr([3, 1, 3, 2, 1]).unique().collect()
(3, 1, 2)
>>> Itr(["apple", "avocado", "banana"]).unique(lambda s: s[0]).collect()
('apple', 'banana')
```

### `unzip`

```python
unzip(self: Itr[tuple[U, V]]) -> tuple[Itr[U], Itr[V]]
```

Splits the iterator of pairs into two iterators, one over the first elements and one over the second.

**Returns:**\
tuple[Itr[U], Itr[V]]: A tuple containing two Itr instances. The first contains all first elements,\
and the second contains all second elements from the original iterator of pairs.

**Note:**\
This implementation does not materialize the entire iterator at once. It uses itertools.tee to split the iterator,\
and then maps over each to extract the respective elements.

**Example:**

```python
>>> nums, chars = Itr([(1, "a"), (2, "b")]).unzip()
>>> nums.collect(), chars.collect()
((1, 2), ('a', 'b'))
```

### `value_counts`

```python
value_counts(self) -> Itr[tuple[T, int]]
```

Returns an iterator over the number of times each distinct item appears, most common first.

Like pandas' `value_counts`. Ties are ordered by first appearance. Items must be hashable, and the
result can be collected into a dict.

This method is **eager**: it consumes the whole iterator immediately, so do not use it on an infinite
iterator.

**Returns:**\
Itr[tuple[T, int]]: An iterator of (value, count) pairs in descending count order.

**Example:**

```python
>>> Itr("abracadabra").value_counts().collect()
(('a', 5), ('b', 2), ('r', 2), ('c', 1), ('d', 1))
```

### `zip`

```python
zip(self, other: Iterable[U], *, strict: bool = False) -> Itr[tuple[T, U]]
```

Yield pairs of items from this iterator and another iterable, stopping at the end of the shorter one.

**Args:**\
other (Iterable[U]): The other iterable.\
strict (bool): If True, raise `ValueError` (when the shorter input runs out, since this is lazy) if the\
inputs differ in length, as with the `zip` builtin. Defaults to False.

**Returns:**\
Itr[tuple[T, U]]: An iterator of paired items.

**Example:**

```python
>>> Itr([1, 2, 3]).zip("ab").collect()
((1, 'a'), (2, 'b'))
```

### `zip_longest`

```python
zip_longest(self, other: Iterable[U], *, fillvalue: V | None = None) -> Itr[tuple[T | V | None, U | V | None]]
```

Yield pairs of items from this iterator and another iterable, padding the shorter with `fillvalue`.

Unlike `zip`, iteration continues until the longer input is exhausted, with missing values replaced by
`fillvalue`.

**Args:**\
other (Iterable[U]): The other iterable.\
fillvalue (V | None): The value used to pad the shorter input. Defaults to None.

**Returns:**\
Itr[tuple[T | V | None, U | V | None]]: An iterator of paired items.

**Example:**

```python
>>> Itr([1, 2, 3]).zip_longest("ab", fillvalue="-").collect()
((1, 'a'), (2, 'b'), (3, '-'))
```
