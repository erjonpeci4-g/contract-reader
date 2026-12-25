"""python -m tests.test_notice"""
from reader import notice
from reader.ask import place, shown

LONG = ["at least sixty (60) days prior to the expiration of the term",
        "written notice of at least 3 months before any renewal",
        '"Notice Period" means six (6) months before the end of the then current term.']
NOT_LONG = ["This Agreement will automatically renew for successive one-year terms unless terminated.",
            "Either party shall notify the other in writing of its intention not to renew.",
            "Notice must be sent by post."]


def test_how_long():
    assert all(map(notice.could_be, LONG))
    assert not any(map(notice.says_how_long, NOT_LONG))


def test_plain_termination_is_left_out():
    assert not notice.could_be("Either party may terminate this Agreement on 60 days written notice.")


def test_shown():
    class S:
        start, end, page, text = 0, 1, 1, "x"
    found = [place("notice", 0, score, [S]) for score in (1.0, 3.0, 2.5)] + [place("notice", 1, 9.0, [])]
    assert [f["score"] for f in shown(found, "notice")] == [3.0, 2.5]
    assert shown([place("notice", 0, -1.0, [S])], "notice") == []


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
