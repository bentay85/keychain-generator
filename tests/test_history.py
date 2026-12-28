from backend.history import History


def test_push_undo_redo():
    h = History(10)
    assert h.current is None and not h.can_undo and not h.can_redo
    h.reset("a")
    h.push("b")
    h.push("c")
    assert h.current == "c" and h.steps_back == 2
    assert h.undo() and h.current == "b" and h.can_redo
    assert h.redo() and h.current == "c" and not h.can_redo
    assert not h.redo()


def test_push_drops_the_redo_branch():
    h = History(10)
    h.reset("a")
    h.push("b")
    h.push("c")
    h.undo()
    h.push("d")
    assert h.states == ["a", "b", "d"] and not h.can_redo


def test_history_is_trimmed_to_the_last_actions():
    h = History(3)
    h.reset(0)
    trimmed = [h.push(i) for i in range(1, 7)]
    assert h.states == [3, 4, 5, 6]  # last 3 actions + the state before them
    assert sum(trimmed) == 3 and h.pos == 3
    assert not History(3).undo()
