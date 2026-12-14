import pathlib

import pytest
from newsletter import subscribe
from orders import create_order
from users import create_user
from validators import validate_email, validate_positive_int


def test_validators():
    assert validate_email('A@B.io') == 'a@b.io'
    with pytest.raises(ValueError, match='invalid email'):
        validate_email('nope')
    assert validate_positive_int(3, 'n') == 3
    for bad in (0, -1, True, 1.5, '2'):
        with pytest.raises(ValueError, match='n must be a positive int'):
            validate_positive_int(bad, 'n')


def test_public_behavior_unchanged():
    assert create_user('Ann@Ex.com', 30) == {'email': 'ann@ex.com', 'age': 30}
    assert create_order('B@x.org', 2) == {'contact': 'b@x.org', 'quantity': 2}
    assert subscribe('c@d.net', 7) == {'email': 'c@d.net', 'every': 7}
    with pytest.raises(ValueError, match='age must be a positive int'):
        create_user('a@b.co', 0)
    with pytest.raises(ValueError, match='invalid email'):
        create_order('bad', 1)
    with pytest.raises(ValueError, match='frequency_days must be a positive int'):
        subscribe('a@b.co', True)


@pytest.mark.parametrize('mod', ['users.py', 'orders.py', 'newsletter.py'])
def test_modules_use_shared_validators(mod):
    src = pathlib.Path(mod).read_text()
    assert 'validators' in src
    assert 'import re' not in src and 're.fullmatch' not in src
