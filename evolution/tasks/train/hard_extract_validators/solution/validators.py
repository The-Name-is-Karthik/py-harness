import re

_EMAIL = re.compile(r'[^@\s]+@[^@\s]+\.[a-z]{2,}')


def validate_email(value):
    if not _EMAIL.fullmatch(value.lower()):
        raise ValueError('invalid email')
    return value.lower()


def validate_positive_int(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f'{name} must be a positive int')
    return value
