import re


def subscribe(email, frequency_days):
    if not re.fullmatch(r'[^@\s]+@[^@\s]+\.[a-z]{2,}', email.lower()):
        raise ValueError('invalid email')
    if not isinstance(frequency_days, int) or isinstance(frequency_days, bool) or frequency_days <= 0:
        raise ValueError('frequency_days must be a positive int')
    return {'email': email.lower(), 'every': frequency_days}
